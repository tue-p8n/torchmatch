"""
Persistent Triton solver of the classical Hungarian (Munkres) method.

The solver keeps a slack matrix in column-major float32, padded to the
square side ``K = max(rows, cols)``, and runs the step machine of starred
and primed zeros. The near-zero entries of the slack matrix are kept as a
sparse list, split into buckets of ``512 * 2**ceil(log2(K))`` linear
indices. After the reductions and the first collection of zeros, steps 2 to
6 and every decision between them run in one cooperative launch: each step
is a phase over all programs, closed by a device-wide barrier, and each
decision reads per-program flags that every program reduces to the same
value, so all programs take the same branches. The starring (step 2) and
priming (step 4) phases split the buckets over the programs and settle
races on the row and column covers with atomics.

Within one outer iteration several augmenting paths may be flipped at once
(step 5), and the covers are updated concurrently from all buckets, so the
assignment found can depend on the order in which the GPU resolves the
atomics. A slack entry counts as a zero below ``1e-6``.

Every loop of the step machine has an iteration cap, every pointer walk a
step limit, and every barrier a spin limit; hitting one raises instead of
hanging. The launch is cooperative, so a grid whose programs cannot all be
resident at once fails to launch instead of deadlocking at a barrier.

The wrapper applies the input semantics of the other solvers: the costs
are cast to float32, NaN and ``-inf`` are rejected, ``+inf`` marks a
forbidden pair and is replaced by the finite sentinel
``lo + (K + 1) * (hi - lo + 1)`` over the finite range ``[lo, hi]`` with 0,
which makes the solver maximize the number of allowed matches first, the
padding cells of a rectangular problem hold 0, and a row matched along a
forbidden pair or a padding column comes back as ``-1``.
"""

from __future__ import annotations

import math
import threading

import torch
import triton
import triton.language as tl

from torchmatch.assignment._triton._persistent import (
    WorkspaceCache,
    check_not_capturing,
    next_pow2,
    resident_programs,
)

__all__ = ["munkres"]

#: Tolerance under which a slack entry counts as a zero.
EPS = 1e-6
#: Initial value of every minimum reduction, and the value a covered cell
#: contributes to the dual-update minimum.
COST_INF = float("inf")
_EPS = tl.constexpr(EPS)
_COST_INF = tl.constexpr(COST_INF)

_COLS_PER_BUCKET = 512
# Lanes of one program of the starring and priming phases.
_STEP_BLOCK = 1024
# Lanes of one program of the elementwise phases over the slack matrix.
_FULL_BLOCK = 512
# Lanes of one program of the phases over one side of the matrix.
_SIDE_BLOCK = 64
# Spins at a device-wide barrier before it gives up and flags an error.
_SPIN_CAP = tl.constexpr(1 << 22)

_ERRORS = {
    1: "munkres: non-positive minimum in the dual update",
    2: "munkres: iteration limit exceeded; the solver state is inconsistent",
    3: "munkres: a device-wide barrier timed out; not every program was resident",
}


@triton.jit
def _init_kernel(
    cover_row_ptr,
    column_of_star_at_row_ptr,
    cover_column_ptr,
    row_of_star_at_column_ptr,
    size,
    BLOCK: tl.constexpr,
):
    # Clears the covers and the stars.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = i < size
    zero = tl.zeros((BLOCK,), tl.int32)
    tl.store(cover_row_ptr + i, zero, mask=inside)
    tl.store(column_of_star_at_row_ptr + i, zero - 1, mask=inside)
    tl.store(cover_column_ptr + i, zero, mask=inside)
    tl.store(row_of_star_at_column_ptr + i, zero - 1, mask=inside)


@triton.jit
def _compress_kernel(
    slack_ptr,
    zeros_ptr,
    zeros_size_b_ptr,
    total,
    log2_data_block_size,
    BLOCK: tl.constexpr,
):
    # Appends the linear index of every near-zero slack entry to the list of
    # its bucket.
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < total
    x = tl.load(slack_ptr + i, mask=inside, other=1.0)
    near_zero = inside & (x > -_EPS) & (x < _EPS)
    bucket = i >> log2_data_block_size
    slot = tl.atomic_add(
        zeros_size_b_ptr + bucket, tl.full((BLOCK,), 1, tl.int64), mask=near_zero
    )
    tl.store(zeros_ptr + (bucket << log2_data_block_size) + slot, i, mask=near_zero)


@triton.jit
def _grid_sync(ctrl_ptr, epoch, nprog):
    # Device-wide barrier: each program adds one arrival to a counter that
    # only grows, then waits until all programs have arrived for this epoch.
    # Correct only while every program of the grid is resident at once; a
    # wait that never ends flags error 3 and returns timed_out=1 so the
    # caller aborts instead of spinning through further barriers.
    tl.debug_barrier()
    tl.atomic_add(ctrl_ptr + 1, 1, sem="release")
    target = (epoch + 1) * nprog
    seen = tl.atomic_add(ctrl_ptr + 1, 0, sem="acquire")
    spins = 0
    while (seen < target) & (spins < _SPIN_CAP):
        seen = tl.atomic_add(ctrl_ptr + 1, 0, sem="acquire")
        spins += 1
    timed_out = (seen < target).to(tl.int32)
    if timed_out != 0:
        tl.store(ctrl_ptr, 3)
    tl.debug_barrier()
    return epoch + 1, timed_out


@triton.jit
def _exchange(
    x_ptr, use, value, other, pid, nprog, ctrl_ptr, epoch, PBLOCK: tl.constexpr
):
    # Publishes one value per program and returns all of them after a
    # barrier. Consecutive exchanges alternate between two buffers, so a
    # buffer is rewritten only after every program has passed the barrier
    # that follows the reads of its previous contents.
    buffer = x_ptr + (use % 2) * PBLOCK
    tl.store(buffer + pid, value)
    epoch, timed_out = _grid_sync(ctrl_ptr, epoch, nprog)
    lane = tl.arange(0, PBLOCK)
    values = tl.load(buffer + lane, mask=lane < nprog, other=other, volatile=True)
    return values, epoch, timed_out


@triton.jit
def _p_step_2(
    pid,
    nprog,
    n_buckets,
    zeros_ptr,
    zeros_size_b_ptr,
    cover_row_ptr,
    cover_column_ptr,
    row_of_star_at_column_ptr,
    column_of_star_at_row_ptr,
    size,
    log2_data_block_size,
    max_passes,
    BLOCK: tl.constexpr,
):
    # Stars a zero of each row and column that is still free, over the
    # buckets of this program. A zero whose row was claimed but whose column
    # was taken meanwhile releases the row, and the bucket is swept again.
    lane = tl.arange(0, BLOCK)
    one = tl.full((BLOCK,), 1, tl.int32)
    any_repeat = 0
    stuck = 0
    for bucket in range(pid, n_buckets, nprog):
        n = tl.load(zeros_size_b_ptr + bucket, volatile=True).to(tl.int32)
        base = zeros_ptr + (bucket.to(tl.int64) << log2_data_block_size)
        repeat = 1
        passes = 0
        while (repeat != 0) & (passes < max_passes):
            tl.debug_barrier()
            repeat = 0
            for start in range(0, n, BLOCK):
                j = start + lane
                inside = j < n
                z = tl.load(base + j, mask=inside, other=0, volatile=True)
                row = (z % size).to(tl.int32)
                col = (z // size).to(tl.int32)
                free = (
                    inside
                    & (
                        tl.load(
                            cover_row_ptr + row, mask=inside, other=1, volatile=True
                        )
                        == 0
                    )
                    & (
                        tl.load(
                            cover_column_ptr + col, mask=inside, other=1, volatile=True
                        )
                        == 0
                    )
                )
                got_row = free & (
                    tl.atomic_xchg(cover_row_ptr + row, one, mask=free) == 0
                )
                got_col = got_row & (
                    tl.atomic_xchg(cover_column_ptr + col, one, mask=got_row) == 0
                )
                tl.store(row_of_star_at_column_ptr + col, row, mask=got_col)
                tl.store(column_of_star_at_row_ptr + row, col, mask=got_col)
                lost = got_row & ~got_col
                tl.store(cover_row_ptr + row, one * 0, mask=lost)
                repeat = tl.maximum(repeat, tl.max(lost.to(tl.int32), axis=0))
            tl.debug_barrier()
            any_repeat = tl.maximum(any_repeat, repeat)
            passes += 1
        stuck = tl.maximum(stuck, repeat)
    return any_repeat, stuck


@triton.jit
def _p_step_4(
    pid,
    nprog,
    n_buckets,
    zeros_ptr,
    zeros_size_b_ptr,
    cover_row_ptr,
    cover_column_ptr,
    column_of_star_at_row_ptr,
    column_of_prime_at_row_ptr,
    size,
    log2_data_block_size,
    max_passes,
    BLOCK: tl.constexpr,
):
    # Primes every uncovered zero, over the buckets of this program. A primed
    # zero with a star in its row covers the row and uncovers the star's
    # column; one without flags the transition to the augmentation step.
    lane = tl.arange(0, BLOCK)
    one = tl.full((BLOCK,), 1, tl.int32)
    any_found = 0
    any_goto_5 = 0
    stuck = 0
    for bucket in range(pid, n_buckets, nprog):
        n = tl.load(zeros_size_b_ptr + bucket, volatile=True).to(tl.int32)
        base = zeros_ptr + (bucket.to(tl.int64) << log2_data_block_size)
        goto_5 = 0
        found = 1
        passes = 0
        while (found != 0) & (goto_5 == 0) & (passes < max_passes):
            tl.debug_barrier()
            found = 0
            for start in range(0, n, BLOCK):
                j = start + lane
                inside = j < n
                z = tl.load(base + j, mask=inside, other=0, volatile=True)
                row = (z % size).to(tl.int32)
                col = (z // size).to(tl.int32)
                star = tl.load(
                    column_of_star_at_row_ptr + row,
                    mask=inside,
                    other=-1,
                    volatile=True,
                )
                uncovered = (
                    inside
                    & (
                        tl.load(
                            cover_column_ptr + col, mask=inside, other=1, volatile=True
                        )
                        == 0
                    )
                    & (
                        tl.load(
                            cover_row_ptr + row, mask=inside, other=1, volatile=True
                        )
                        == 0
                    )
                )
                found = tl.maximum(found, tl.max(uncovered.to(tl.int32), axis=0))
                tl.store(column_of_prime_at_row_ptr + row, col, mask=uncovered)
                starred = uncovered & (star >= 0)
                tl.store(cover_row_ptr + row, one, mask=starred)
                # Release order: the row cover is visible before the column
                # is uncovered.
                tl.atomic_xchg(
                    cover_column_ptr + star, one * 0, mask=starred, sem="release"
                )
                unstarred = uncovered & (star < 0)
                goto_5 = tl.maximum(goto_5, tl.max(unstarred.to(tl.int32), axis=0))
            tl.debug_barrier()
            any_found = tl.maximum(any_found, found)
            passes += 1
        any_goto_5 = tl.maximum(any_goto_5, goto_5)
        stuck = tl.maximum(stuck, ((found != 0) & (goto_5 == 0)).to(tl.int32))
    return any_found, any_goto_5, stuck


@triton.jit
def _p_step_3(
    pid,
    nprog,
    n_chunks,
    row_of_star_at_column_ptr,
    cover_row_ptr,
    cover_column_ptr,
    size,
    BLOCK: tl.constexpr,
):
    # Uncovers every row, covers every starred column, and counts the stars.
    count = 0
    for chunk in range(pid, n_chunks, nprog):
        i = chunk * BLOCK + tl.arange(0, BLOCK)
        inside = i < size
        starred = (
            tl.load(row_of_star_at_column_ptr + i, mask=inside, other=-1, volatile=True)
            >= 0
        ).to(tl.int32)
        tl.store(cover_row_ptr + i, starred * 0, mask=inside)
        tl.store(cover_column_ptr + i, starred, mask=inside)
        count += tl.sum(starred, axis=0)
    return count


@triton.jit
def _p_step_4_init(
    pid,
    nprog,
    n_chunks,
    column_of_prime_at_row_ptr,
    row_of_green_at_column_ptr,
    size,
    BLOCK: tl.constexpr,
):
    # Clears the primes and the recorded path columns.
    for chunk in range(pid, n_chunks, nprog):
        i = chunk * BLOCK + tl.arange(0, BLOCK)
        inside = i < size
        none = tl.full((BLOCK,), -1, tl.int32)
        tl.store(column_of_prime_at_row_ptr + i, none, mask=inside)
        tl.store(row_of_green_at_column_ptr + i, none, mask=inside)


@triton.jit
def _p_min_uncovered(
    pid,
    nprog,
    n_chunks,
    slack_ptr,
    cover_row_ptr,
    cover_column_ptr,
    total,
    size,
    BLOCK: tl.constexpr,
):
    # Minimum uncovered slack over this program's chunks; the update below
    # touches the same chunks, so each slack entry stays with one program.
    # A cell whose row or column is covered counts as COST_INF.
    acc = tl.full((BLOCK,), _COST_INF, tl.float32)
    for chunk in range(pid, n_chunks, nprog):
        i = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        inside = i < total
        x = tl.load(slack_ptr + i, mask=inside, other=_COST_INF)
        covered = (
            tl.load(cover_row_ptr + i % size, mask=inside, other=1, volatile=True) != 0
        ) | (
            tl.load(cover_column_ptr + i // size, mask=inside, other=1, volatile=True)
            != 0
        )
        acc = tl.minimum(acc, tl.where(covered | ~inside, _COST_INF, x))
    return tl.min(acc, axis=0)


@triton.jit
def _p_update_and_compress(
    pid,
    nprog,
    n_chunks,
    slack_ptr,
    cover_row_ptr,
    cover_column_ptr,
    m,
    zeros_ptr,
    zeros_size_b_ptr,
    total,
    size,
    log2_data_block_size,
    BLOCK: tl.constexpr,
):
    # The dual update over this program's chunks: the minimum is added where
    # both the row and the column are covered and subtracted where neither
    # is; then every near-zero entry is appended to its bucket.
    for chunk in range(pid, n_chunks, nprog):
        i = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        inside = i < total
        x = tl.load(slack_ptr + i, mask=inside, other=1.0)
        covers = tl.load(
            cover_row_ptr + i % size, mask=inside, other=1, volatile=True
        ) + tl.load(cover_column_ptr + i // size, mask=inside, other=0, volatile=True)
        x = tl.where(covers == 2, x + m, tl.where(covers == 0, x - m, x))
        tl.store(slack_ptr + i, x, mask=inside & (covers != 1))
        near_zero = inside & (x > -_EPS) & (x < _EPS)
        bucket = i >> log2_data_block_size
        slot = tl.atomic_add(
            zeros_size_b_ptr + bucket, tl.full((BLOCK,), 1, tl.int64), mask=near_zero
        )
        tl.store(zeros_ptr + (bucket << log2_data_block_size) + slot, i, mask=near_zero)


@triton.jit
def _p_step_5a(
    pid,
    nprog,
    n_chunks,
    column_of_prime_at_row_ptr,
    column_of_star_at_row_ptr,
    row_of_star_at_column_ptr,
    row_of_green_at_column_ptr,
    size,
    BLOCK: tl.constexpr,
):
    # From each primed row without a star, walks the alternating path (star
    # in the column, prime in its row) and records, for each column on it,
    # the row whose prime lies there. Returns whether a walk broke off or
    # exceeded its step limit.
    broken_any = 0
    for chunk in range(pid, n_chunks, nprog):
        i = chunk * BLOCK + tl.arange(0, BLOCK)
        inside = i < size
        col = tl.load(
            column_of_prime_at_row_ptr + i, mask=inside, other=-1, volatile=True
        )
        star = tl.load(
            column_of_star_at_row_ptr + i, mask=inside, other=0, volatile=True
        )
        active = inside & (col >= 0) & (star < 0)
        tl.store(row_of_green_at_column_ptr + col, i, mask=active)
        steps = 0
        while (tl.max(active.to(tl.int32), axis=0) != 0) & (steps <= size):
            row = tl.load(
                row_of_star_at_column_ptr + col, mask=active, other=-1, volatile=True
            )
            active = active & (row >= 0)
            col = tl.load(
                column_of_prime_at_row_ptr + row, mask=active, other=-1, volatile=True
            )
            broken = active & (col < 0)
            active = active & (col >= 0)
            tl.store(row_of_green_at_column_ptr + col, row, mask=active)
            broken_any = tl.maximum(broken_any, tl.max(broken.to(tl.int32), axis=0))
            steps += 1
        broken_any = tl.maximum(broken_any, tl.max(active.to(tl.int32), axis=0))
    return broken_any


@triton.jit
def _p_step_5b(
    pid,
    nprog,
    n_chunks,
    column_of_star_at_row_ptr,
    row_of_star_at_column_ptr,
    row_of_green_at_column_ptr,
    size,
    BLOCK: tl.constexpr,
):
    # From each column with a recorded prime but without a star, stars the
    # primes along the path and moves each displaced star's column on.
    # Returns whether a walk broke off or exceeded its step limit.
    broken_any = 0
    for chunk in range(pid, n_chunks, nprog):
        j = chunk * BLOCK + tl.arange(0, BLOCK)
        inside = j < size
        row = tl.load(
            row_of_green_at_column_ptr + j, mask=inside, other=-1, volatile=True
        )
        star_row = tl.load(
            row_of_star_at_column_ptr + j, mask=inside, other=0, volatile=True
        )
        active = inside & (row >= 0) & (star_row < 0)
        next_col = tl.load(
            column_of_star_at_row_ptr + row, mask=active, other=-1, volatile=True
        )
        tl.store(column_of_star_at_row_ptr + row, j, mask=active)
        tl.store(row_of_star_at_column_ptr + j, row, mask=active)
        active = active & (next_col >= 0)
        steps = 0
        while (tl.max(active.to(tl.int32), axis=0) != 0) & (steps <= size):
            row = tl.load(
                row_of_green_at_column_ptr + next_col,
                mask=active,
                other=-1,
                volatile=True,
            )
            broken = active & (row < 0)
            active = active & (row >= 0)
            col = next_col
            next_col = tl.load(
                column_of_star_at_row_ptr + row, mask=active, other=-1, volatile=True
            )
            tl.store(column_of_star_at_row_ptr + row, col, mask=active)
            tl.store(row_of_star_at_column_ptr + col, row, mask=active)
            active = active & (next_col >= 0)
            broken_any = tl.maximum(broken_any, tl.max(broken.to(tl.int32), axis=0))
            steps += 1
        broken_any = tl.maximum(broken_any, tl.max(active.to(tl.int32), axis=0))
    return broken_any


@triton.jit
def _persistent_kernel(
    slack_ptr,
    zeros_ptr,
    zeros_size_b_ptr,
    cover_row_ptr,
    cover_column_ptr,
    column_of_star_at_row_ptr,
    row_of_star_at_column_ptr,
    column_of_prime_at_row_ptr,
    row_of_green_at_column_ptr,
    xint_ptr,
    xflt_ptr,
    ctrl_ptr,
    size,
    total,
    n_buckets,
    log2_data_block_size,
    cap,
    nprog,
    n_full_chunks,
    n_side_chunks,
    STEP_BLOCK: tl.constexpr,
    FULL_BLOCK: tl.constexpr,
    SIDE_BLOCK: tl.constexpr,
    PBLOCK: tl.constexpr,
):
    # Steps 2 to 6 and the decisions between them. Each step is a phase over
    # all programs, closed by a barrier; each decision reads the per-program
    # flags of the phase, which every program reduces to the same value, so
    # all programs take the same branches. ctrl holds [error, barrier
    # counter, statistics].
    pid = tl.program_id(0)
    epoch = 0
    use = 0
    error = 0

    # Step 2, repeated while a race was lost.
    again = 1
    n_2 = 0
    while (again != 0) & (error == 0):
        repeat, stuck = _p_step_2(
            pid,
            nprog,
            n_buckets,
            zeros_ptr,
            zeros_size_b_ptr,
            cover_row_ptr,
            cover_column_ptr,
            row_of_star_at_column_ptr,
            column_of_star_at_row_ptr,
            size,
            log2_data_block_size,
            cap,
            STEP_BLOCK,
        )
        values, epoch, timed_out = _exchange(
            xint_ptr, use, repeat | (stuck << 2), 0, pid, nprog, ctrl_ptr, epoch, PBLOCK
        )
        use += 1
        again = tl.max(values & 1, axis=0)
        n_2 += 1
        if timed_out != 0:
            error = 3
        elif (tl.max(values & 4, axis=0) != 0) | ((n_2 >= cap) & (again != 0)):
            error = 2

    done = 0
    n_outer = 0
    n_4 = 0
    n_6 = 0
    while (done == 0) & (error == 0) & (n_outer < cap):
        # Step 3: done once every column is starred.
        count = _p_step_3(
            pid,
            nprog,
            n_side_chunks,
            row_of_star_at_column_ptr,
            cover_row_ptr,
            cover_column_ptr,
            size,
            SIDE_BLOCK,
        )
        values, epoch, timed_out = _exchange(
            xint_ptr, use, count, 0, pid, nprog, ctrl_ptr, epoch, PBLOCK
        )
        use += 1
        if timed_out != 0:
            error = 3
        elif tl.sum(values, axis=0) >= size:
            done = 1
        else:
            _p_step_4_init(
                pid,
                nprog,
                n_side_chunks,
                column_of_prime_at_row_ptr,
                row_of_green_at_column_ptr,
                size,
                SIDE_BLOCK,
            )
            epoch, timed_out = _grid_sync(ctrl_ptr, epoch, nprog)
            if timed_out != 0:
                error = 3
            goto_5 = 0
            rounds = 0
            while (goto_5 == 0) & (error == 0) & (rounds < cap):
                # Step 4, repeated while it found zeros and none ended a path.
                relaunch = 1
                launches = 0
                while (relaunch != 0) & (error == 0):
                    found, ends, stuck = _p_step_4(
                        pid,
                        nprog,
                        n_buckets,
                        zeros_ptr,
                        zeros_size_b_ptr,
                        cover_row_ptr,
                        cover_column_ptr,
                        column_of_star_at_row_ptr,
                        column_of_prime_at_row_ptr,
                        size,
                        log2_data_block_size,
                        cap,
                        STEP_BLOCK,
                    )
                    values, epoch, timed_out = _exchange(
                        xint_ptr,
                        use,
                        found | (ends << 1) | (stuck << 2),
                        0,
                        pid,
                        nprog,
                        ctrl_ptr,
                        epoch,
                        PBLOCK,
                    )
                    use += 1
                    goto_5 = tl.max(values & 2, axis=0)
                    relaunch = ((tl.max(values & 1, axis=0) != 0) & (goto_5 == 0)).to(
                        tl.int32
                    )
                    launches += 1
                    n_4 += 1
                    if timed_out != 0:
                        error = 3
                    elif (tl.max(values & 4, axis=0) != 0) | (
                        (launches >= cap) & (relaunch != 0)
                    ):
                        error = 2
                if (goto_5 == 0) & (error == 0):
                    # Step 6: dual update by the minimum uncovered slack.
                    if pid == 0:
                        lane = tl.arange(0, PBLOCK)
                        for start in range(0, n_buckets, PBLOCK):
                            tl.store(
                                zeros_size_b_ptr + start + lane,
                                tl.zeros((PBLOCK,), tl.int64),
                                mask=start + lane < n_buckets,
                            )
                    part = _p_min_uncovered(
                        pid,
                        nprog,
                        n_full_chunks,
                        slack_ptr,
                        cover_row_ptr,
                        cover_column_ptr,
                        total,
                        size,
                        FULL_BLOCK,
                    )
                    minima, epoch, timed_out = _exchange(
                        xflt_ptr,
                        use,
                        part,
                        _COST_INF,
                        pid,
                        nprog,
                        ctrl_ptr,
                        epoch,
                        PBLOCK,
                    )
                    use += 1
                    m = tl.min(minima, axis=0)
                    n_6 += 1
                    if timed_out != 0:
                        error = 3
                    elif (m <= 0) | (m == _COST_INF) | (m != m):
                        error = 1
                    else:
                        _p_update_and_compress(
                            pid,
                            nprog,
                            n_full_chunks,
                            slack_ptr,
                            cover_row_ptr,
                            cover_column_ptr,
                            m,
                            zeros_ptr,
                            zeros_size_b_ptr,
                            total,
                            size,
                            log2_data_block_size,
                            FULL_BLOCK,
                        )
                        epoch, timed_out = _grid_sync(ctrl_ptr, epoch, nprog)
                        if timed_out != 0:
                            error = 3
                rounds += 1
            if (goto_5 == 0) & (error == 0):
                error = 2
            if error == 0:
                # Step 5: flip the alternating paths.
                broken = _p_step_5a(
                    pid,
                    nprog,
                    n_side_chunks,
                    column_of_prime_at_row_ptr,
                    column_of_star_at_row_ptr,
                    row_of_star_at_column_ptr,
                    row_of_green_at_column_ptr,
                    size,
                    SIDE_BLOCK,
                )
                epoch, timed_out = _grid_sync(ctrl_ptr, epoch, nprog)
                if timed_out != 0:
                    error = 3
                else:
                    broken |= _p_step_5b(
                        pid,
                        nprog,
                        n_side_chunks,
                        column_of_star_at_row_ptr,
                        row_of_star_at_column_ptr,
                        row_of_green_at_column_ptr,
                        size,
                        SIDE_BLOCK,
                    )
                    epoch, timed_out = _grid_sync(ctrl_ptr, epoch, nprog)
                    if timed_out != 0:
                        error = 3
                    elif broken != 0:
                        tl.store(ctrl_ptr, 2)
        n_outer += 1
    if (done == 0) & (error == 0):
        error = 2
    if pid == 0:
        if error != 0:
            tl.store(ctrl_ptr, error)
        tl.store(ctrl_ptr + 2, n_2)
        tl.store(ctrl_ptr + 3, n_outer)
        tl.store(ctrl_ptr + 4, n_4)
        tl.store(ctrl_ptr + 5, n_6)
        tl.store(ctrl_ptr + 6, epoch)


def _inf_sentinel(cost: torch.Tensor, side: int) -> float:
    # The +inf sentinel lo + (K + 1) * (hi - lo + 1) over the finite range
    # [lo, hi] with 0, evaluated in float32, from one host read. Rejects NaN
    # and -inf.
    finite = torch.isfinite(cost)
    stats = torch.stack(
        [
            torch.isnan(cost).any().float(),
            (cost == -math.inf).any().float(),
            torch.where(finite, cost, 0).amin().clamp(max=0),
            torch.where(finite, cost, 0).amax().clamp(min=0),
        ]
    ).cpu()
    has_nan, has_neg_inf = stats[:2].tolist()
    if has_nan:
        msg = (
            "munkres: cost matrix contains NaN; use +inf for forbidden pairs, "
            "NaN signals an upstream bug"
        )
        raise RuntimeError(msg)
    if has_neg_inf:
        msg = "munkres: cost matrix contains -inf; -inf has no forbidden-edge meaning"
        raise RuntimeError(msg)
    lo, hi = stats[2], stats[3]
    one = torch.ones((), dtype=torch.float32)
    side_t = torch.tensor(float(side), dtype=torch.float32)
    sentinel = lo + (side_t + one) * (hi - lo + one)
    if not torch.isfinite(sentinel):
        msg = (
            "munkres: cost range too large for the +inf sentinel to stay finite "
            "in float32; rescale the costs"
        )
        raise RuntimeError(msg)
    return sentinel.item()


def _iteration_cap(side: int) -> int:
    # Each repeated pass or round of a step stars, primes, or matches at
    # least one more of the side's rows or columns, so a consistent solver
    # state never needs more than about `side` of them.
    return 2 * side + 16


class _Workspace:
    """Buffers and the persistent launch configuration of one side K on one device."""

    def __init__(self, size: int, device: torch.device) -> None:
        self.lock = threading.Lock()
        self.size = size
        self.device = device
        self.total = total = size * size
        self.n_buckets = max(math.ceil(size / _COLS_PER_BUCKET), 1)
        log2_size = math.ceil(math.log2(size)) if size > 1 else 0
        self.log2_dbs = log2_size + math.ceil(math.log2(_COLS_PER_BUCKET))
        self.cap = _iteration_cap(size)
        self.n_full = triton.cdiv(total, _FULL_BLOCK)
        self.n_side = triton.cdiv(size, _SIDE_BLOCK)

        self.state = torch.empty((6, size), dtype=torch.int32, device=device)
        (
            self.cover_row,
            self.cover_column,
            self.column_of_star_at_row,
            self.row_of_star_at_column,
            self.column_of_prime_at_row,
            self.row_of_green_at_column,
        ) = self.state
        self.slack = torch.empty((total,), dtype=torch.float32, device=device)
        self.zeros = torch.empty((total,), dtype=torch.int64, device=device)
        self.zeros_size_b = torch.zeros(
            (self.n_buckets,), dtype=torch.int64, device=device
        )
        self.ctrl = torch.zeros((8,), dtype=torch.int32, device=device)
        self._configure()

    def _persistent_args(self, nprog: int) -> tuple:
        return (
            self.slack,
            self.zeros,
            self.zeros_size_b,
            self.cover_row,
            self.cover_column,
            self.column_of_star_at_row,
            self.row_of_star_at_column,
            self.column_of_prime_at_row,
            self.row_of_green_at_column,
            self.xint,
            self.xflt,
            self.ctrl,
            self.size,
            self.total,
            self.n_buckets,
            self.log2_dbs,
            self.cap,
            nprog,
            self.n_full,
            self.n_side,
        )

    def _persistent_options(self, nprog: int) -> dict:
        return {
            "num_warps": self.num_warps,
            "launch_cooperative_grid": True,
            "STEP_BLOCK": _STEP_BLOCK,
            "FULL_BLOCK": _FULL_BLOCK,
            "SIDE_BLOCK": _SIDE_BLOCK,
            "PBLOCK": max(16, next_pow2(nprog)),
        }

    def _configure(self) -> None:
        # Small problems are bound by barrier latency and run fastest on one
        # wide program per multiprocessor; large ones by the bandwidth of the
        # dual update and run fastest on more, narrower programs (measured on
        # an RTX 3050 Laptop GPU at K = 64, 256 and 1024). The grid holds as
        # many programs per multiprocessor as its threads, registers, and
        # shared memory allow.
        self.num_warps, max_per_sm = (16, 1) if self.size <= 512 else (4, 4)
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        width = max(16, next_pow2(max_per_sm * sms))
        self.xint = torch.empty((2, width), dtype=torch.int32, device=self.device)
        self.xflt = torch.empty_like(self.xint, dtype=torch.float32)
        nprog = sms
        for per_sm in range(max_per_sm, 0, -1):
            nprog = per_sm * sms
            compiled = _persistent_kernel.warmup(
                *self._persistent_args(nprog),
                grid=(nprog,),
                **self._persistent_options(nprog),
            )
            if resident_programs(compiled, self.device, per_sm) >= nprog:
                break
        self.nprog = nprog

    def solve(self) -> torch.Tensor:
        """Run the solver on ``slack``; return the column of each row's star (int64)."""
        size = self.size
        _init_kernel[(self.n_side,)](
            self.cover_row,
            self.column_of_star_at_row,
            self.cover_column,
            self.row_of_star_at_column,
            size,
            BLOCK=_SIDE_BLOCK,
        )
        # Subtract the minimum of each column of the solver, then of each
        # row, and empty the zero lists of the previous solve.
        self.zeros_size_b.zero_()
        matrix = self.slack.view(size, size)  # matrix[col, row]
        matrix -= matrix.amin(dim=1, keepdim=True)
        matrix -= matrix.amin(dim=0, keepdim=True)
        _compress_kernel[(self.n_full,)](
            self.slack,
            self.zeros,
            self.zeros_size_b,
            self.total,
            self.log2_dbs,
            BLOCK=_FULL_BLOCK,
        )
        self.ctrl.zero_()
        _persistent_kernel[(self.nprog,)](
            *self._persistent_args(self.nprog), **self._persistent_options(self.nprog)
        )
        # Copied out before the host read, so that the copy is queued while
        # the workspace is still held.
        stars = self.column_of_star_at_row.long()
        error = int(self.ctrl[0].item())
        if error:
            raise RuntimeError(_ERRORS.get(error, f"munkres: solver error {error}"))
        return stars


_WORKSPACES: WorkspaceCache[_Workspace] = WorkspaceCache(_Workspace)


def munkres(cost: torch.Tensor) -> torch.Tensor:
    """
    Solve one ``(N, M)`` assignment problem on its CUDA device.

    Returns ``(N,)`` int64: the column of each row, or ``-1`` for a row left
    unmatched or matched along a forbidden (``+inf``) pair. The costs are
    cast to float32, and any of N > M, N == M, N < M is allowed. Raises
    ``RuntimeError`` on NaN or ``-inf`` costs, on a cost range too large for
    a finite sentinel, on a solver state that exceeds an iteration limit,
    and inside CUDA graph capture, since the solver reads flags back to the
    host. Concurrent calls from several threads are safe: a call holds its
    workspace for the whole solve.
    """
    if cost.device.type != "cuda":
        msg = "munkres: cost must be a CUDA tensor"
        raise RuntimeError(msg)
    if cost.dim() != 2:
        msg = "munkres: cost must be 2-dimensional"
        raise RuntimeError(msg)
    rows, cols = cost.shape
    with torch.cuda.device(cost.device):
        if rows == 0 or cols == 0:
            return torch.full((rows,), -1, dtype=torch.long, device=cost.device)
        check_not_capturing("munkres")
        cost_in = cost.to(torch.float32).contiguous()
        side = max(rows, cols)
        sentinel = _inf_sentinel(cost_in, side)
        cost_f = torch.where(torch.isinf(cost_in), sentinel, cost_in)
        ws = _WORKSPACES.get(side, cost.device)
        with ws.lock:
            square = ws.slack.view(side, side)
            if rows != cols:
                # Padding cells hold 0, not the sentinel: each assignment
                # uses the same number of padding cells, so any constant
                # leaves the optimal real pairs unchanged, and 0 keeps the
                # reduced padding cells exact. Sentinel padding leaves the
                # rounding of `sentinel - column minimum` (about 1e-4 in
                # float32 for K = 1000) in the padding rows, which makes
                # wide problems miss the optimum.
                square.zero_()
            # Column-major (cols, rows) block in the top left of the square.
            square[:cols, :rows] = cost_f.t()
            stars = ws.solve()[:rows]
        result = torch.where((stars >= 0) & (stars < cols), stars, -1)
        picked = cost_in.gather(1, result.clamp(min=0)[:, None])[:, 0]
        return torch.where((result >= 0) & torch.isinf(picked), -1, result)
