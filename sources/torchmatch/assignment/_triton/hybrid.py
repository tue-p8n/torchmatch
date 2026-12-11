"""
Persistent Triton solver of the adaptive (hybrid) primed-zeros Hungarian method.

The solver keeps a matching on the zeros of a reduced-cost matrix and grows
it one outer iteration at a time. Before each iteration, the host looks at
how many matches the previous one added: more than one, and the next
iteration runs classical single-path augmentation (prime uncovered zeros,
cover rows, shift the duals by the smallest uncovered slack until a prime
lands in an unmatched row, then flip the alternating paths); one or none,
and it runs tree augmentation (grow the equality-subgraph search tree from
every free row at once, breadth first, with separate tree duals, then
augment along every path that reached a free column). The first iteration
decides on the size of the greedy initial matching.

Step 2 (greedy matching of zeros, repeated while a race was lost), the
priming and dual updates of a classical pass, and a whole tree pass each run
as one cooperative launch, whose programs meet at device-wide barriers; the
host reads the match count once per outer iteration. Before a classical pass
that follows a tree pass, the tree duals are folded into the slack matrix
and the zeros are collected again, so that both paths work from one
consistent reduced cost.

Every loop and pointer walk is bounded, and every barrier has a spin limit;
hitting one raises instead of hanging. The launches are cooperative, so a
grid whose programs cannot all be resident at once fails to launch instead
of deadlocking at a barrier.

Layout: the costs are converted to float32, ``+inf`` is replaced by the
sentinel ``lo + (K + 1) * (hi - lo + 1)`` of the finite range ``[lo, hi]``
with 0, and the transposed matrix is padded with 0 to a square of side
``K = max(rows, cols)``. Element ``i`` of that square belongs to row
``i % K`` and column ``i // K`` of the caller's problem. The duals are
float64. A row matched along a forbidden pair or to a padding column comes
back as ``-1``.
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

__all__ = ["hybrid"]

#: Slack tolerance: a reduced cost in ``(-EPS_DEFAULT, EPS_DEFAULT)`` is zero.
EPS_DEFAULT = 1e-6
#: Value of a masked cell in the minimum reductions.
COST_INF = float("inf")
#: Starting value of the smallest uncovered column slack of the tree path.
THETA_START = float("inf")

# Vertex states of the search tree.
DORMANT = 0
ACTIVE = 1
VISITED = 2
REVERSE = 3
AUGMENT = 4

# Control buffer: the bucket sizes of the zeros list, then these slots.
_F_REPEAT = 0  # a step-2 or step-4 pass has to run again
_F_GOTO_5 = 1  # an augmenting path was found
_F_NMATCH = 2  # matches counted by step 3
_F_ERROR = 3  # error bits
_F_SIZE = 4  # frontier size of the tree expansion
_F_SIZE_B = 5  # size of the compacted augmentation vertices
_F_BAR = 6  # arrivals at the device-wide barrier
_F_PGOTO = 7  # augmenting path found in a tree pass
_F_SLOT = 8  # three (repeat, goto 5) pairs, rotating per round
_F_LEN = 14
_F_READ = 6  # slots the host reads after each pass

# Error bits.
_E_STEPS = 1  # a loop exceeded its iteration limit
_E_WALK = 2 | 4 | 8 | 16  # a pointer walk broke off or exceeded its step limit
_E_NONPOS = 64
_E_BARRIER = 128
_E_NAN = 256
_E_NEG_INF = 512
_E_OVERFLOW = 1024

#: Spins at a device-wide barrier before it gives up and flags an error.
_SPIN_LIMIT = 1 << 22

#: Zeros per bucket chunk in steps 2 and 4: one per thread of a full block.
_ZERO_BLOCK = 1024
_BLOCK = 256
#: Elements per program, one per thread, of the matrix compression.
_FULL_BLOCK = 512
_SMALL_BLOCK = 64

# Compile-time copies of the constants for the kernels.
_K_COST_INF = tl.constexpr(COST_INF)
_K_EPS = tl.constexpr(EPS_DEFAULT)
_K_DORMANT = tl.constexpr(DORMANT)
_K_ACTIVE = tl.constexpr(ACTIVE)
_K_VISITED = tl.constexpr(VISITED)
_K_REVERSE = tl.constexpr(REVERSE)
_K_AUGMENT = tl.constexpr(AUGMENT)
_K_NMATCH = tl.constexpr(_F_NMATCH)
_K_ERROR = tl.constexpr(_F_ERROR)
_K_F_SIZE = tl.constexpr(_F_SIZE)
_K_F_BAR = tl.constexpr(_F_BAR)
_K_F_PGOTO = tl.constexpr(_F_PGOTO)
_K_F_SLOT = tl.constexpr(_F_SLOT)
_K_E_NONPOS = tl.constexpr(_E_NONPOS)
_K_E_BARRIER = tl.constexpr(_E_BARRIER)
_K_E_NAN = tl.constexpr(_E_NAN)
_K_E_NEG_INF = tl.constexpr(_E_NEG_INF)
_K_E_OVERFLOW = tl.constexpr(_E_OVERFLOW)
_K_SPIN_LIMIT = tl.constexpr(_SPIN_LIMIT)
_K_THETA_START = tl.constexpr(THETA_START)


# ------------------------------------------------------ input and output


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["cost_ptr"])
def _stats_kernel(cost_ptr, stats_ptr, flags_ptr, n: tl.int32, BLOCK: tl.constexpr):
    """Range of the finite costs with 0, and the NaN and -inf flags."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    x = tl.load(cost_ptr + i, mask=valid, other=0.0)
    finite = valid & (x == x) & (tl.abs(x) != float("inf"))
    v = tl.where(finite, x, 0.0)
    tl.atomic_min(stats_ptr, tl.min(v, axis=0))
    tl.atomic_max(stats_ptr + 1, tl.max(v, axis=0))
    if tl.max((valid & (x != x)).to(tl.int32), axis=0) != 0:
        tl.atomic_or(flags_ptr + _K_ERROR, _K_E_NAN)
    if tl.max((valid & (x == -float("inf"))).to(tl.int32), axis=0) != 0:
        tl.atomic_or(flags_ptr + _K_ERROR, _K_E_NEG_INF)


@triton.jit(
    do_not_specialize=["rows", "cols", "K"],
    do_not_specialize_on_alignment=["cost_ptr"],
)
def _square_kernel(
    cost_ptr,
    square_ptr,
    stats_ptr,
    flags_ptr,
    rows: tl.int32,
    cols: tl.int32,
    K: tl.int32,
    BLOCK: tl.constexpr,
):
    """
    Write the transposed square; +inf becomes the sentinel, padding is 0.

    The padding cells of a rectangular problem take one constant, 0: every
    assignment of the square uses the same number of them, so the constant
    does not change which real pairs are optimal, and unlike the sentinel it
    leaves the reductions of mixed rows exact. Launched without
    floating-point contraction, so the sentinel is rounded to float32 after
    every operation.
    """
    lo = tl.load(stats_ptr)
    hi = tl.load(stats_ptr + 1)
    side = K.to(tl.float32) + 1.0
    sentinel = lo + side * (hi - lo + 1.0)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < K.to(tl.int64) * K
    l = i % K  # noqa: E741
    c = i // K
    inside = valid & (l < rows) & (c < cols)
    x = tl.load(cost_ptr + l * cols + c, mask=inside, other=0.0)
    x = tl.where(tl.abs(x) == float("inf"), sentinel, x)
    tl.store(square_ptr + i, tl.where(inside, x, 0.0), mask=valid)
    if tl.program_id(0) == 0:
        if tl.abs(sentinel) == float("inf"):
            tl.atomic_or(flags_ptr + _K_ERROR, _K_E_OVERFLOW)


@triton.jit(
    do_not_specialize=["rows", "cols"],
    do_not_specialize_on_alignment=["cost_ptr", "out_ptr"],
)
def _output_kernel(
    col_ass_ptr, cost_ptr, out_ptr, rows: tl.int32, cols: tl.int32, BLOCK: tl.constexpr
):
    """Each row's column, or -1 for padding columns and forbidden pairs."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = r < rows
    c = tl.load(col_ass_ptr + r, mask=valid, other=-1)
    ok = valid & (c >= 0) & (c < cols)
    x = tl.load(cost_ptr + r.to(tl.int64) * cols + c, mask=ok, other=0.0)
    res = tl.where(ok & (tl.abs(x) != float("inf")), c, -1)
    tl.store(out_ptr + r, res.to(tl.int64), mask=valid)


# ------------------------------------------------------------------ step 1


@triton.jit
def _row_reduce_kernel(slack_ptr, row_min_ptr, K, BLOCK: tl.constexpr):
    """Subtract its minimum from each row of the slack matrix."""
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    low = tl.full((BLOCK,), _K_COST_INF, tl.float32)
    for start in range(0, K, BLOCK):
        idx = start + lane
        x = tl.load(slack_ptr + row * K + idx, mask=idx < K, other=_K_COST_INF)
        low = tl.minimum(low, x)
    m = tl.min(low, axis=0)
    tl.store(row_min_ptr + row, m.to(tl.float64))
    for start in range(0, K, BLOCK):
        idx = start + lane
        x = tl.load(slack_ptr + row * K + idx, mask=idx < K)
        tl.store(slack_ptr + row * K + idx, x - m, mask=idx < K)


@triton.jit
def _col_min_kernel(slack_ptr, col_min_ptr, K, BLOCK: tl.constexpr):
    """Store the minimum of each column of the slack matrix."""
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = col < K
    low = tl.full((BLOCK,), _K_COST_INF, tl.float32)
    for row in range(0, K):
        x = tl.load(
            slack_ptr + row.to(tl.int64) * K + col, mask=valid, other=_K_COST_INF
        )
        low = tl.minimum(low, x)
    tl.store(col_min_ptr + col, low.to(tl.float64), mask=valid)


@triton.jit
def _col_sub_kernel(slack_ptr, col_min_ptr, K, BLOCK: tl.constexpr):
    """Subtract its column minimum from each element of one row."""
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    for start in range(0, K, BLOCK):
        idx = start + lane
        valid = idx < K
        m = tl.load(col_min_ptr + idx, mask=valid).to(tl.float32)
        x = tl.load(slack_ptr + row * K + idx, mask=valid)
        tl.store(slack_ptr + row * K + idx, x - m, mask=valid)


# ------------------------------------------------------------------ step 2


@triton.jit
def _init_kernel(
    row_ass_ptr, col_ass_ptr, row_cover_ptr, col_cover_ptr, K, BLOCK: tl.constexpr
):
    """Clear the assignment and the covers."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < K
    tl.store(col_ass_ptr + i, tl.full((BLOCK,), -1, tl.int32), mask=valid)
    tl.store(row_ass_ptr + i, tl.full((BLOCK,), -1, tl.int32), mask=valid)
    tl.store(row_cover_ptr + i, tl.zeros((BLOCK,), tl.int32), mask=valid)
    tl.store(col_cover_ptr + i, tl.zeros((BLOCK,), tl.int32), mask=valid)


@triton.jit
def _append_zeros(i, zero, zeros_ptr, zeros_size_ptr, L2DBS, DBS):
    """Append the flat indices ``i`` flagged by ``zero`` to their buckets."""
    bucket = i >> L2DBS
    base = i & ~(DBS - 1)
    slot = tl.atomic_add(
        zeros_size_ptr + bucket, tl.full(i.shape, 1, tl.int64), mask=zero
    )
    tl.store(zeros_ptr + base + slot, i, mask=zero)


@triton.jit
def _compress_matrix_kernel(
    zeros_ptr, zeros_size_ptr, slack_ptr, K2, L2DBS, DBS, BLOCK: tl.constexpr
):
    """Collect the near-zero elements of the slack matrix into buckets."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < K2
    x = tl.load(slack_ptr + i, mask=valid, other=1.0)
    zero = valid & (x > -_K_EPS) & (x < _K_EPS)
    _append_zeros(i, zero, zeros_ptr, zeros_size_ptr, L2DBS, DBS)


# ------------------------------------------------------------------ step 3


@triton.jit
def _step3_kernel(
    row_ass_ptr, row_cover_ptr, col_cover_ptr, ctl_ptr, K, BLOCK: tl.constexpr
):
    """Clear the row covers, cover the matched columns, and count them."""
    lane = tl.arange(0, BLOCK)
    total = 0
    for start in range(0, K, BLOCK):
        i = start + lane
        valid = i < K
        matched = valid & (tl.load(row_ass_ptr + i, mask=valid, other=-1) >= 0)
        tl.store(row_cover_ptr + i, tl.zeros((BLOCK,), tl.int32), mask=valid)
        tl.store(col_cover_ptr + i, matched.to(tl.int32), mask=valid)
        total += tl.sum(matched.to(tl.int32), axis=0)
    tl.store(ctl_ptr + _K_NMATCH, total)


# ------------------------------------------------- classical steps 4, 5, 6


@triton.jit
def _classical_s4_init_kernel(col_visited_ptr, row_visited_ptr, K, BLOCK: tl.constexpr):
    """Clear the primes (per row) and the path marks (per column)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < K
    tl.store(col_visited_ptr + i, tl.full((BLOCK,), -1, tl.int32), mask=valid)
    tl.store(row_visited_ptr + i, tl.full((BLOCK,), -1, tl.int32), mask=valid)


@triton.jit
def _s5a_kernel(col_visited_ptr, row_visited_ptr, row_ass_ptr, col_ass_ptr, ctl_ptr, K):
    """From one unmatched primed row, mark the alternating path by column."""
    i = tl.program_id(0)
    c = tl.load(col_visited_ptr + i)
    a = tl.load(col_ass_ptr + i)
    if (c >= 0) & (a < 0):
        tl.store(row_visited_ptr + c, i)
        r = tl.load(row_ass_ptr + c)
        steps = 0
        while (r >= 0) & (steps <= K):
            c = tl.load(col_visited_ptr + r)
            ok = c >= 0
            tl.store(row_visited_ptr + c, r, mask=ok)
            r = tl.where(ok, tl.load(row_ass_ptr + c, mask=ok, other=-1), -2)
            steps += 1
        if r != -1:
            tl.atomic_or(ctl_ptr + _K_ERROR, 2)


@triton.jit
def _s5b_kernel(row_visited_ptr, row_ass_ptr, col_ass_ptr, ctl_ptr, K):
    """From one unmatched path column, flip the path back to its start row."""
    j = tl.program_id(0)
    r = tl.load(row_visited_ptr + j)
    a = tl.load(row_ass_ptr + j)
    if (r >= 0) & (a < 0):
        c2 = tl.load(col_ass_ptr + r)
        tl.store(col_ass_ptr + r, j)
        tl.store(row_ass_ptr + j, r)
        steps = 0
        while (c2 >= 0) & (steps <= K):
            r = tl.load(row_visited_ptr + c2)
            ok = r >= 0
            c0 = c2
            c2 = tl.where(ok, tl.load(col_ass_ptr + r, mask=ok, other=-1), -2)
            tl.store(col_ass_ptr + r, c0, mask=ok)
            tl.store(row_ass_ptr + c0, r, mask=ok)
            steps += 1
        if c2 != -1:
            tl.atomic_or(ctl_ptr + _K_ERROR, 4)


# --------------------------------------------------------- tree steps


@triton.jit
def _compact_body(
    visited_ptr, out_ptr, size_ptr, K, MARK: tl.constexpr, BLOCK: tl.constexpr
):
    """
    Stream compaction in index order, in one program.

    With ``MARK``, the active vertices are collected and marked visited;
    otherwise, those marked for reverse traversal or augmentation.
    """
    lane = tl.arange(0, BLOCK)
    carry = 0
    for start in range(0, K, BLOCK):
        i = start + lane
        valid = i < K
        v = tl.load(visited_ptr + i, mask=valid, other=_K_DORMANT)
        if MARK:
            flag = valid & (v == _K_ACTIVE)
        else:
            flag = valid & ((v == _K_REVERSE) | (v == _K_AUGMENT))
        f = flag.to(tl.int32)
        slot = carry + tl.cumsum(f, axis=0) - f
        tl.store(out_ptr + slot, i, mask=flag)
        if MARK:
            tl.store(
                visited_ptr + i, tl.full((BLOCK,), _K_VISITED, tl.int32), mask=flag
            )
        carry += tl.sum(f, axis=0)
    tl.store(size_ptr, carry)


@triton.jit
def _theta(col_slack_ptr, col_cover_ptr, K, BLOCK: tl.constexpr):
    """Half the smallest uncovered column slack, from THETA_START, in float64."""
    lane = tl.arange(0, BLOCK)
    low = tl.full((BLOCK,), _K_THETA_START, tl.float64)
    for start in range(0, K, BLOCK):
        j = start + lane
        open_ = (j < K) & (tl.load(col_cover_ptr + j, mask=j < K, other=1) == 0)
        s = tl.load(col_slack_ptr + j, mask=open_, other=0.0).to(tl.float64)
        low = tl.minimum(low, tl.where(open_, s, low))
    return tl.min(low, axis=0) / 2


@triton.jit
def _tree_dual_body(
    i,
    valid,
    theta,
    row_duals_ptr,
    col_duals_ptr,
    col_slack_ptr,
    row_cover_ptr,
    col_cover_ptr,
    col_parents_ptr,
    row_visited_ptr,
):
    # Shift the tree duals by theta; a column whose slack reaches zero
    # reactivates its parent row.
    rc = tl.load(row_cover_ptr + i, mask=valid, other=0)
    cc = tl.load(col_cover_ptr + i, mask=valid, other=1)
    rd = tl.load(row_duals_ptr + i, mask=valid, other=0.0)
    cd = tl.load(col_duals_ptr + i, mask=valid, other=0.0)
    tl.store(row_duals_ptr + i, tl.where(rc == 0, rd + theta, rd - theta), mask=valid)
    tl.store(col_duals_ptr + i, tl.where(cc == 1, cd - theta, cd + theta), mask=valid)
    open_ = valid & (cc != 1)
    s = tl.load(col_slack_ptr + i, mask=open_, other=1.0) - (2 * theta).to(tl.float32)
    tl.store(col_slack_ptr + i, s, mask=open_)
    zero = open_ & (s > -_K_EPS) & (s < _K_EPS)
    parent = tl.load(col_parents_ptr + i, mask=zero, other=-1)
    tl.store(
        row_visited_ptr + parent,
        tl.full(i.shape, _K_ACTIVE, tl.int32),
        mask=zero & (parent >= 0),
    )


@triton.jit
def _fold_tree_duals_kernel(
    slack_ptr, row_duals_ptr, col_duals_ptr, K, K2, BLOCK: tl.constexpr
):
    """Subtract the tree duals from the slack, as the tree path reads it."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < K2
    rd = tl.load(row_duals_ptr + i % K, mask=valid, other=0.0)
    cd = tl.load(col_duals_ptr + i // K, mask=valid, other=0.0)
    x = tl.load(slack_ptr + i, mask=valid, other=0.0)
    tl.store(slack_ptr + i, x - (rd + cd).to(tl.float32), mask=valid)


# --------------------------------------------- persistent passes


@triton.jit
def _grid_barrier(bar_ptr, target, alive, ctl_ptr):
    """Wait until ``target`` arrivals; on a timeout, flag an error and stop."""
    tl.debug_barrier()
    tl.atomic_add(bar_ptr, 1, sem="release", scope="gpu")
    seen = tl.atomic_add(bar_ptr, 0, sem="acquire", scope="gpu")
    spins = 0
    while (seen < target) & (spins < _K_SPIN_LIMIT):
        seen = tl.atomic_add(bar_ptr, 0, sem="acquire", scope="gpu")
        spins += 1
    tl.debug_barrier()
    if seen < target:
        tl.atomic_or(ctl_ptr + _K_ERROR, _K_E_BARRIER)
    return alive & (seen >= target).to(tl.int32)


@triton.jit
def _step2_bucket(
    bucket,
    count,
    zeros_ptr,
    row_cover_ptr,
    col_cover_ptr,
    row_ass_ptr,
    col_ass_ptr,
    K,
    L2DBS,
    MAX_PASSES,
    BLOCK: tl.constexpr,
):
    """
    Greedily match the zeros of one bucket; return ``(conflict, stuck)``.

    A zero whose row and column are both free claims the row, then the
    column; when the column is lost to another zero, the row is released
    and the bucket is scanned again.
    """
    bucket = bucket.to(tl.int64)
    lane = tl.arange(0, BLOCK)
    conflict_any = 0
    repeat = 1
    passes = 0
    while (repeat != 0) & (passes < MAX_PASSES):
        repeat = 0
        for start in range(0, count, BLOCK):
            j = start + lane
            valid = j < count
            z = tl.load(zeros_ptr + (bucket << L2DBS) + j, mask=valid, other=0)
            l = (z % K).to(tl.int32)  # noqa: E741
            c = (z // K).to(tl.int32)
            rc = tl.load(row_cover_ptr + l, mask=valid, other=1, volatile=True)
            cc = tl.load(col_cover_ptr + c, mask=valid, other=1, volatile=True)
            free = valid & (rc == 0) & (cc == 0)
            old_row = tl.atomic_xchg(
                row_cover_ptr + l, tl.full((BLOCK,), 1, tl.int32), mask=free
            )
            row_won = free & (old_row == 0)
            old_col = tl.atomic_xchg(
                col_cover_ptr + c, tl.full((BLOCK,), 1, tl.int32), mask=row_won
            )
            won = row_won & (old_col == 0)
            lost = row_won & (old_col != 0)
            tl.store(row_ass_ptr + c, l, mask=won)
            tl.store(col_ass_ptr + l, c, mask=won)
            tl.store(row_cover_ptr + l, tl.zeros((BLOCK,), tl.int32), mask=lost)
            hit = tl.max(lost.to(tl.int32), axis=0)
            repeat = repeat | hit
            conflict_any = conflict_any | hit
        tl.debug_barrier()
        passes += 1
    return conflict_any, repeat


@triton.jit
def _s4_bucket(
    bucket,
    count,
    row_cover_ptr,
    col_cover_ptr,
    col_visited_ptr,
    zeros_ptr,
    col_ass_ptr,
    K,
    L2DBS,
    MAX_PASSES,
    BLOCK: tl.constexpr,
):
    """
    Prime the uncovered zeros of one bucket; return ``(found, goto 5, stuck)``.

    A primed zero in a matched row covers that row and uncovers the column
    of its match; one in an unmatched row ends the step with an augmenting
    path. The bucket is scanned until a pass primes nothing.
    """
    bucket = bucket.to(tl.int64)
    lane = tl.arange(0, BLOCK)
    found = 1
    found_any = 0
    goto_5 = 0
    passes = 0
    while (found != 0) & (goto_5 == 0) & (passes < MAX_PASSES):
        found = 0
        for start in range(0, count, BLOCK):
            j = start + lane
            valid = j < count
            z = tl.load(zeros_ptr + (bucket << L2DBS) + j, mask=valid, other=0)
            l = (z % K).to(tl.int32)  # noqa: E741
            c = (z // K).to(tl.int32)
            c1 = tl.load(col_ass_ptr + l, mask=valid, other=-1)
            cc = tl.load(col_cover_ptr + c, mask=valid, other=1, volatile=True)
            rc = tl.load(row_cover_ptr + l, mask=valid, other=1, volatile=True)
            hit = valid & (cc == 0) & (rc == 0)
            tl.store(col_visited_ptr + l, c, mask=hit)
            starred = hit & (c1 >= 0)
            tl.store(row_cover_ptr + l, tl.full((BLOCK,), 1, tl.int32), mask=starred)
            # The release orders the row cover before the column uncover.
            tl.atomic_xchg(
                col_cover_ptr + c1,
                tl.zeros((BLOCK,), tl.int32),
                mask=starred,
                sem="release",
            )
            found = found | tl.max(hit.to(tl.int32), axis=0)
            goto_5 = goto_5 | tl.max((hit & (c1 < 0)).to(tl.int32), axis=0)
        found_any = found_any | found
        tl.debug_barrier()
        passes += 1
    return found_any, goto_5, (found != 0) & (goto_5 == 0)


@triton.jit
def _step2_persistent_kernel(
    zeros_ptr,
    zeros_size_ptr,
    row_cover_ptr,
    col_cover_ptr,
    row_ass_ptr,
    col_ass_ptr,
    ctl_ptr,
    K,
    L2DBS,
    NP,
    MAX_PASSES,
    MAX_ROUNDS,
    NB4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Step 2 with its repeat loop inside: rounds end at a device barrier."""
    pid = tl.program_id(0)
    alive = 1
    phase = 0
    rounds = 0
    again = 1
    while (alive != 0) & (again != 0) & (rounds < MAX_ROUNDS):
        slot = ctl_ptr + _K_F_SLOT + (rounds % 3) * 2
        for b in range(pid, NB4, NP):
            count = tl.load(zeros_size_ptr + b)
            conflict, stuck = _step2_bucket(
                b,
                count,
                zeros_ptr,
                row_cover_ptr,
                col_cover_ptr,
                row_ass_ptr,
                col_ass_ptr,
                K,
                L2DBS,
                MAX_PASSES,
                BLOCK,
            )
            if conflict != 0:
                tl.store(slot, 1)
            if stuck != 0:
                tl.atomic_or(ctl_ptr + _K_ERROR, 1)
        phase += 1
        alive = _grid_barrier(ctl_ptr + _K_F_BAR, phase * NP, alive, ctl_ptr)
        rep = tl.load(slot, volatile=True)
        err = tl.load(ctl_ptr + _K_ERROR, volatile=True)
        if pid == 0:
            other = ctl_ptr + _K_F_SLOT + ((rounds + 2) % 3) * 2
            tl.store(other, 0)
            tl.store(other + 1, 0)
        again = ((rep != 0) & (err == 0)).to(tl.int32)
        rounds += 1
    if (again != 0) & (alive != 0) & (pid == 0):
        tl.atomic_or(ctl_ptr + _K_ERROR, 1)


@triton.jit
def _classical_persistent_kernel(
    slack_ptr,
    row_cover_ptr,
    col_cover_ptr,
    col_visited_ptr,
    zeros_ptr,
    zeros_size_ptr,
    col_ass_ptr,
    row_duals_ptr,
    col_duals_ptr,
    min_vect_ptr,
    ctl_ptr,
    K,
    K2,
    L2DBS,
    DBS,
    NP,
    MAX_PASSES,
    MAX_ROUNDS,
    NB4: tl.constexpr,
    NB4P: tl.constexpr,
    ZB: tl.constexpr,
    EB: tl.constexpr,
    MB: tl.constexpr,
):
    """
    Steps 4 and 6 of one classical pass, until an augmenting path is found.

    Step 4 splits the buckets over the programs and repeats while any bucket
    primed a zero; step 6 spreads the minimum, the dual update, and the
    slack update over every program. Device barriers separate the phases.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, EB)
    alive = 1
    phase = 0
    rounds = 0
    outer = 0
    goto_5 = 0
    while (alive != 0) & (goto_5 == 0) & (outer < MAX_ROUNDS):
        again = 1
        inner = 0
        while (alive != 0) & (again != 0) & (inner < MAX_ROUNDS):
            slot = ctl_ptr + _K_F_SLOT + (rounds % 3) * 2
            for b in range(pid, NB4, NP):
                count = tl.load(zeros_size_ptr + b)
                found_any, g, stuck = _s4_bucket(
                    b,
                    count,
                    row_cover_ptr,
                    col_cover_ptr,
                    col_visited_ptr,
                    zeros_ptr,
                    col_ass_ptr,
                    K,
                    L2DBS,
                    MAX_PASSES,
                    ZB,
                )
                if found_any != 0:
                    tl.store(slot, 1)
                if g != 0:
                    tl.store(slot + 1, 1)
                if stuck:
                    tl.atomic_or(ctl_ptr + _K_ERROR, 1)
            phase += 1
            alive = _grid_barrier(ctl_ptr + _K_F_BAR, phase * NP, alive, ctl_ptr)
            rep = tl.load(slot, volatile=True)
            g_all = tl.load(slot + 1, volatile=True)
            err = tl.load(ctl_ptr + _K_ERROR, volatile=True)
            if pid == 0:
                other = ctl_ptr + _K_F_SLOT + ((rounds + 2) % 3) * 2
                tl.store(other, 0)
                tl.store(other + 1, 0)
            if err != 0:
                alive = alive & 0
            again = ((rep != 0) & (g_all == 0)).to(tl.int32)
            goto_5 = (g_all != 0).to(tl.int32)
            rounds += 1
            inner += 1
        if (alive != 0) & (goto_5 == 0):
            # Step 6: the smallest uncovered slack.
            low = tl.full((EB,), _K_COST_INF, tl.float32)
            for start in range(pid.to(tl.int64) * EB, K2, NP * EB):
                i = start + lane
                valid = i < K2
                rc = tl.load(row_cover_ptr + i % K, mask=valid, other=1)
                cc = tl.load(col_cover_ptr + i // K, mask=valid, other=1)
                open_ = valid & ~((rc == 1) | (cc == 1))
                x = tl.load(slack_ptr + i, mask=open_, other=_K_COST_INF)
                low = tl.minimum(low, tl.where(open_, x, _K_COST_INF))
            tl.store(min_vect_ptr + pid, tl.min(low, axis=0))
            phase += 1
            alive = _grid_barrier(ctl_ptr + _K_F_BAR, phase * NP, alive, ctl_ptr)
            j = tl.arange(0, MB)
            m = tl.min(
                tl.load(
                    min_vect_ptr + j, mask=j < NP, other=_K_COST_INF, volatile=True
                ),
                axis=0,
            )
            if (m <= 0) | (m == _K_COST_INF) | (m != m):
                if pid == 0:
                    tl.atomic_or(ctl_ptr + _K_ERROR, _K_E_NONPOS)
                alive = alive & 0
            else:
                half = m.to(tl.float64) / 2
                for start in range(pid * EB, K, NP * EB):
                    i = start + lane
                    valid = i < K
                    rc = tl.load(row_cover_ptr + i, mask=valid, other=0)
                    cc = tl.load(col_cover_ptr + i, mask=valid, other=0)
                    rd = tl.load(row_duals_ptr + i, mask=valid, other=0.0)
                    cd = tl.load(col_duals_ptr + i, mask=valid, other=0.0)
                    tl.store(
                        row_duals_ptr + i,
                        tl.where(rc == 0, rd + half, rd - half),
                        mask=valid,
                    )
                    tl.store(
                        col_duals_ptr + i,
                        tl.where(cc == 0, cd + half, cd - half),
                        mask=valid,
                    )
                if pid == 0:
                    zb = tl.arange(0, NB4P)
                    tl.store(
                        zeros_size_ptr + zb, tl.zeros((NB4P,), tl.int64), mask=zb < NB4
                    )
                phase += 1
                alive = _grid_barrier(ctl_ptr + _K_F_BAR, phase * NP, alive, ctl_ptr)
                for start in range(pid.to(tl.int64) * EB, K2, NP * EB):
                    i = start + lane
                    valid = i < K2
                    l = i % K  # noqa: E741
                    c = i // K
                    reg = tl.load(slack_ptr + i, mask=valid, other=1.0)
                    covers = tl.load(row_cover_ptr + l, mask=valid, other=1) + tl.load(
                        col_cover_ptr + c, mask=valid, other=0
                    )
                    reg = tl.where(
                        covers == 2, reg + m, tl.where(covers == 0, reg - m, reg)
                    )
                    tl.store(
                        slack_ptr + i, reg, mask=valid & ((covers == 2) | (covers == 0))
                    )
                    zero = valid & (reg > -_K_EPS) & (reg < _K_EPS)
                    _append_zeros(i, zero, zeros_ptr, zeros_size_ptr, L2DBS, DBS)
                phase += 1
                alive = _grid_barrier(ctl_ptr + _K_F_BAR, phase * NP, alive, ctl_ptr)
        outer += 1
    if (alive != 0) & (goto_5 == 0) & (pid == 0):
        tl.atomic_or(ctl_ptr + _K_ERROR, 1)


@triton.jit
def _expand_block(
    col,
    frontier_ptr,
    n,
    costs_ptr,
    row_duals_ptr,
    col_duals_ptr,
    col_assignments_ptr,
    row_cover_ptr,
    col_cover_ptr,
    row_parents_ptr,
    col_parents_ptr,
    row_visited_ptr,
    col_visited_ptr,
    col_slack_ptr,
    goto_ptr,
    K,
):
    """
    Cover and expand for the columns ``col`` against ``n`` frontier rows.

    A column keeps its smallest slack and the row it came from. Once the
    slack is zero, a matched column is covered and activates its row; a free
    column is marked for reverse traversal.
    """
    valid = col < K
    owner = tl.load(col_assignments_ptr + col, mask=valid, other=-1)
    cover = tl.load(col_cover_ptr + col, mask=valid, other=1)
    best = tl.load(col_slack_ptr + col, mask=valid, other=0.0)
    parent = tl.load(col_parents_ptr + col, mask=valid, other=-1)
    visit = tl.load(col_visited_ptr + col, mask=valid, other=_K_DORMANT)
    col_dual = tl.load(col_duals_ptr + col, mask=valid, other=0.0)
    found = 0
    for p in range(0, n):
        row = tl.load(frontier_ptr + p)
        row_dual = tl.load(row_duals_ptr + row)
        cost = tl.load(costs_ptr + col.to(tl.int64) * K + row, mask=valid, other=0.0)
        slack = cost - (row_dual + col_dual).to(tl.float32)
        open_ = valid & (row != owner) & (cover == 0)
        better = open_ & (slack < best)
        best = tl.where(better, slack, best)
        parent = tl.where(better, row, parent)
        zero = open_ & (best > -_K_EPS) & (best < _K_EPS)
        matched = zero & (owner != -1)
        tl.store(row_parents_ptr + owner, col, mask=matched)
        tl.store(row_cover_ptr + owner, tl.zeros(col.shape, tl.int32), mask=matched)
        cover = tl.where(matched, 1, cover)
        owner_visit = tl.load(row_visited_ptr + owner, mask=matched, other=_K_VISITED)
        tl.store(
            row_visited_ptr + owner,
            tl.full(col.shape, _K_ACTIVE, tl.int32),
            mask=matched & (owner_visit != _K_VISITED),
        )
        free = zero & (owner == -1)
        visit = tl.where(free, _K_REVERSE, visit)
        found = found | tl.max(free.to(tl.int32), axis=0)
        tl.store(row_visited_ptr + row, _K_VISITED)
    tl.store(col_cover_ptr + col, cover, mask=valid)
    tl.store(col_slack_ptr + col, best, mask=valid)
    tl.store(col_parents_ptr + col, parent, mask=valid)
    tl.store(col_visited_ptr + col, visit, mask=valid)
    if found != 0:
        tl.store(goto_ptr, 1)


@triton.jit
def _reverse_walk(
    cur_col,
    row_visited_ptr,
    row_children_ptr,
    col_children_ptr,
    row_parents_ptr,
    col_parents_ptr,
    ctl_ptr,
    K,
):
    # From one free tree column, link the path up to its root row, and mark
    # that root for augmentation.
    cur_row = -1
    steps = 0
    while (cur_col >= 0) & (steps <= K):
        tl.store(col_children_ptr + cur_col, cur_row)
        cur_row = tl.load(col_parents_ptr + cur_col)
        ok = cur_row >= 0
        tl.store(row_children_ptr + cur_row, cur_col, mask=ok)
        cur_col = tl.where(
            ok, tl.load(row_parents_ptr + cur_row, mask=ok, other=-1), -2
        )
        steps += 1
    if cur_col == -1:
        tl.store(row_visited_ptr + cur_row, _K_AUGMENT)
    else:
        tl.atomic_or(ctl_ptr + _K_ERROR, 8)


@triton.jit
def _augment_walk(
    cur_row,
    row_assignments_ptr,
    col_assignments_ptr,
    row_children_ptr,
    col_children_ptr,
    ctl_ptr,
    K,
):
    # From one root row, flip the linked path down to its free column.
    steps = 0
    while (cur_row >= 0) & (steps <= K):
        cur_col = tl.load(row_children_ptr + cur_row)
        ok = cur_col >= 0
        tl.store(row_assignments_ptr + cur_row, cur_col)
        tl.store(col_assignments_ptr + cur_col, cur_row, mask=ok)
        cur_row = tl.where(
            ok, tl.load(col_children_ptr + cur_col, mask=ok, other=-1), -2
        )
        steps += 1
    if cur_row != -1:
        tl.atomic_or(ctl_ptr + _K_ERROR, 16)


@triton.jit
def _tree_persistent_kernel(
    costs_ptr,
    row_duals_ptr,
    col_duals_ptr,
    row_assignments_ptr,
    col_assignments_ptr,
    row_cover_ptr,
    col_cover_ptr,
    row_visited_ptr,
    row_parents_ptr,
    row_children_ptr,
    col_visited_ptr,
    col_parents_ptr,
    col_children_ptr,
    col_slack_ptr,
    frontier_ptr,
    compact_ptr,
    ctl_ptr,
    K,
    NP,
    MAX_ROUNDS,
    CB: tl.constexpr,
    SB: tl.constexpr,
):
    """
    One tree pass: initialization, the breadth-first expansion with its dual
    updates, reverse traversal, and augmentation. Program 0 compacts the
    frontier; every program expands its share of the columns.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, CB)
    bar = ctl_ptr + _K_F_BAR
    alive = 1
    phase = 0
    for start in range(pid * CB, K, NP * CB):
        i = start + lane
        valid = i < K
        free = tl.load(row_assignments_ptr + i, mask=valid, other=0) == -1
        tl.store(row_visited_ptr + i, tl.where(free, _K_ACTIVE, _K_DORMANT), mask=valid)
        tl.store(row_cover_ptr + i, tl.where(free, 0, 1), mask=valid)
        tl.store(col_cover_ptr + i, tl.zeros((CB,), tl.int32), mask=valid)
        tl.store(
            col_slack_ptr + i, tl.full((CB,), float("inf"), tl.float32), mask=valid
        )
        tl.store(col_visited_ptr + i, tl.full((CB,), _K_DORMANT, tl.int32), mask=valid)
        minus = tl.full((CB,), -1, tl.int32)
        tl.store(row_parents_ptr + i, minus, mask=valid)
        tl.store(col_parents_ptr + i, minus, mask=valid)
        tl.store(row_children_ptr + i, minus, mask=valid)
        tl.store(col_children_ptr + i, minus, mask=valid)
    phase += 1
    alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
    n_blocks = tl.cdiv(K, CB)
    goto_5 = 0
    outer = 0
    while (alive != 0) & (goto_5 == 0) & (outer < MAX_ROUNDS):
        expanding = 1
        inner = 0
        while (alive != 0) & (expanding != 0) & (inner < MAX_ROUNDS):
            if pid == 0:
                _compact_body(
                    row_visited_ptr, frontier_ptr, ctl_ptr + _K_F_SIZE, K, True, SB
                )
            phase += 1
            alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
            n = tl.load(ctl_ptr + _K_F_SIZE, volatile=True).to(tl.int32)
            if n == 0:
                expanding = expanding & 0
            else:
                for blk in range(pid, n_blocks, NP):
                    _expand_block(
                        blk * CB + lane,
                        frontier_ptr,
                        n,
                        costs_ptr,
                        row_duals_ptr,
                        col_duals_ptr,
                        col_assignments_ptr,
                        row_cover_ptr,
                        col_cover_ptr,
                        row_parents_ptr,
                        col_parents_ptr,
                        row_visited_ptr,
                        col_visited_ptr,
                        col_slack_ptr,
                        ctl_ptr + _K_F_PGOTO,
                        K,
                    )
                phase += 1
                alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
            inner += 1
        if inner >= MAX_ROUNDS:
            alive = alive & 0
            if pid == 0:
                tl.atomic_or(ctl_ptr + _K_ERROR, 1)
        goto_5 = (tl.load(ctl_ptr + _K_F_PGOTO, volatile=True) != 0).to(tl.int32)
        if (alive != 0) & (goto_5 == 0):
            theta = _theta(col_slack_ptr, col_cover_ptr, K, CB)
            phase += 1
            alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
            for start in range(pid * CB, K, NP * CB):
                i = start + lane
                _tree_dual_body(
                    i,
                    i < K,
                    theta,
                    row_duals_ptr,
                    col_duals_ptr,
                    col_slack_ptr,
                    row_cover_ptr,
                    col_cover_ptr,
                    col_parents_ptr,
                    row_visited_ptr,
                )
            phase += 1
            alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
        outer += 1
    if (alive != 0) & (goto_5 == 0) & (pid == 0):
        tl.atomic_or(ctl_ptr + _K_ERROR, 1)
    if alive != 0:
        if pid == 0:
            _compact_body(
                col_visited_ptr, compact_ptr, ctl_ptr + _K_F_SIZE + 1, K, False, SB
            )
        phase += 1
        alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
        n = tl.load(ctl_ptr + _K_F_SIZE + 1, volatile=True).to(tl.int32)
        for v in range(pid, n, NP):
            _reverse_walk(
                tl.load(compact_ptr + v),
                row_visited_ptr,
                row_children_ptr,
                col_children_ptr,
                row_parents_ptr,
                col_parents_ptr,
                ctl_ptr,
                K,
            )
        phase += 1
        alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
        if pid == 0:
            _compact_body(
                row_visited_ptr, compact_ptr, ctl_ptr + _K_F_SIZE + 1, K, False, SB
            )
        phase += 1
        alive = _grid_barrier(bar, phase * NP, alive, ctl_ptr)
        n = tl.load(ctl_ptr + _K_F_SIZE + 1, volatile=True).to(tl.int32)
        for v in range(pid, n, NP):
            _augment_walk(
                tl.load(compact_ptr + v),
                row_assignments_ptr,
                col_assignments_ptr,
                row_children_ptr,
                col_children_ptr,
                ctl_ptr,
                K,
            )


# --------------------------------------------------------- host side


def _raise_error(code: int) -> None:
    if code & _E_NAN:
        msg = (
            "hybrid: cost matrix contains NaN; use +inf for forbidden pairs, "
            "NaN signals an upstream bug"
        )
    elif code & _E_NEG_INF:
        msg = "hybrid: cost matrix contains -inf; -inf has no forbidden-edge meaning"
    elif code & _E_OVERFLOW:
        msg = (
            "hybrid: cost range too large for the +inf sentinel to stay finite "
            "in float32; rescale the costs"
        )
    elif code & _E_NONPOS:
        msg = "hybrid: non-positive minimum in the dual update"
    elif code & _E_BARRIER:
        msg = "hybrid: a device-wide barrier timed out; not every program was resident"
    else:
        msg = (
            "hybrid: the step machine exceeded its iteration limit or broke "
            f"an alternating path (code {code})"
        )
    raise RuntimeError(msg)


class _Workspace:
    """Buffers and the persistent launch configuration of one (K, device)."""

    def __init__(self, K: int, device: torch.device) -> None:
        self.lock = threading.Lock()
        # Marks the end of the last solve on its stream, so that a solve on
        # another stream waits for it before reusing the buffers.
        self.done: torch.cuda.Event | None = None
        self.K = K
        self.K2 = K * K
        self.device = device
        cols_per_bucket = 512
        self.nb4 = max(math.ceil(K / cols_per_bucket), 1)
        self.dbs = cols_per_bucket * (1 << math.ceil(math.log2(K)))
        self.l2dbs = int(math.log2(self.dbs))
        self.max_passes = 4 * K + 64
        self.max_iterations = 4 * K + 64
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        kp = -(-K // 4) * 4
        names = [
            "row_ass",
            "col_ass",
            "row_cover",
            "col_cover",
            "row_visited",
            "col_visited",
            "t_rv",
            "t_rp",
            "t_rch",
            "t_cv",
            "t_cp",
            "t_cch",
            "frontier",
            "compact",
        ]
        self.i32 = torch.zeros(len(names) * kp, dtype=torch.int32, device=device)
        for n, name in enumerate(names):
            setattr(self, name, self.i32[n * kp : n * kp + K])
        self.f64 = torch.zeros(4 * kp, dtype=torch.float64, device=device)
        self.row_duals, self.col_duals, self.rd_t, self.cd_t = (
            self.f64[n * kp : n * kp + K] for n in range(4)
        )
        self.tree_duals = self.f64[2 * kp : 4 * kp]
        self.slack = torch.empty(self.K2, dtype=torch.float32, device=device)
        mv = max(4 * sms, 256)
        self.f32 = torch.zeros(kp + mv + 8, dtype=torch.float32, device=device)
        self.t_cs = self.f32[:K]
        self.min_vect = self.f32[kp : kp + mv]
        self.stats = self.f32[kp + mv + 4 : kp + mv + 8]
        self.zeros = torch.empty(self.K2, dtype=torch.int64, device=device)
        self.ctl = torch.zeros(self.nb4 + _F_LEN, dtype=torch.int64, device=device)
        self.zsb = self.ctl[: self.nb4]
        self.F = self.ctl[self.nb4 :]
        self.flags_read = self.F[:_F_READ]
        self.zsb_flags = self.ctl[: self.nb4 + 2]
        self.persistent_slots = self.F[_F_BAR:_F_LEN]
        self._configure(sms)

    def _step2_args(self, programs: int) -> tuple:
        return (
            self.zeros,
            self.zsb,
            self.row_cover,
            self.col_cover,
            self.row_ass,
            self.col_ass,
            self.F,
            self.K,
            self.l2dbs,
            programs,
            self.max_passes,
            self.max_iterations,
        )

    def _classical_args(self, programs: int) -> tuple:
        return (
            self.slack,
            self.row_cover,
            self.col_cover,
            self.col_visited,
            self.zeros,
            self.zsb,
            self.col_ass,
            self.row_duals,
            self.col_duals,
            self.min_vect,
            self.F,
            self.K,
            self.K2,
            self.l2dbs,
            self.dbs,
            programs,
            self.max_passes,
            self.max_iterations,
        )

    def _tree_args(self, programs: int) -> tuple:
        return (
            self.slack,
            self.rd_t,
            self.cd_t,
            self.col_ass,
            self.row_ass,
            self.row_cover,
            self.col_cover,
            self.t_rv,
            self.t_rp,
            self.t_rch,
            self.t_cv,
            self.t_cp,
            self.t_cch,
            self.t_cs,
            self.frontier,
            self.compact,
            self.F,
            self.K,
            programs,
            self.max_iterations,
        )

    def _step2_options(self, _programs: int) -> dict:
        return {
            "NB4": self.nb4,
            "BLOCK": _ZERO_BLOCK,
            "num_warps": 32,
            "launch_cooperative_grid": True,
        }

    def _classical_options(self, programs: int) -> dict:
        return {
            "NB4": self.nb4,
            "NB4P": next_pow2(self.nb4),
            "ZB": _ZERO_BLOCK,
            "EB": 1024,
            "MB": next_pow2(programs),
            "num_warps": 32,
            "launch_cooperative_grid": True,
        }

    def _tree_options(self, _programs: int) -> dict:
        return {"CB": 128, "SB": 1024, "num_warps": 4, "launch_cooperative_grid": True}

    def _fit(self, kernel, args, options, programs: int, per_sm: int) -> int:
        # The programs of one pass that fit on the device at once, at most
        # `programs`; the pass loops over the work in strides of the grid.
        compiled = kernel.warmup(*args(programs), grid=(programs,), **options(programs))
        return max(1, min(programs, resident_programs(compiled, self.device, per_sm)))

    def _configure(self, sms: int) -> None:
        # Step 2: at most one program of 32 warps per bucket and multiprocessor;
        # a classical pass: one program of 32 warps per multiprocessor; a
        # tree pass: four programs of 4 warps per multiprocessor.
        self.np_step2 = self._fit(
            _step2_persistent_kernel,
            self._step2_args,
            self._step2_options,
            min(self.nb4, sms),
            1,
        )
        self.np_classical = self._fit(
            _classical_persistent_kernel,
            self._classical_args,
            self._classical_options,
            sms,
            1,
        )
        self.np_tree = self._fit(
            _tree_persistent_kernel, self._tree_args, self._tree_options, 4 * sms, 4
        )

    def _read(self) -> list[int]:
        flags = self.flags_read.tolist()
        if flags[_F_ERROR]:
            _raise_error(flags[_F_ERROR])
        return flags

    def _step3(self) -> None:
        _step3_kernel[(1,)](
            self.row_ass, self.row_cover, self.col_cover, self.F, self.K, BLOCK=1024
        )

    def _compress(self) -> None:
        _compress_matrix_kernel[(triton.cdiv(self.K2, _FULL_BLOCK),)](
            self.zeros,
            self.zsb,
            self.slack,
            self.K2,
            self.l2dbs,
            self.dbs,
            BLOCK=_FULL_BLOCK,
            num_warps=16,
        )

    def _initial(self) -> int:
        # Step 1 (reductions), step 2 (greedy matching of zeros), step 3.
        K, grid = self.K, (triton.cdiv(self.K, _BLOCK),)
        _row_reduce_kernel[(K,)](self.slack, self.row_duals, K, BLOCK=_BLOCK)
        _col_min_kernel[grid](self.slack, self.col_duals, K, BLOCK=_BLOCK)
        _col_sub_kernel[(K,)](self.slack, self.col_duals, K, BLOCK=_BLOCK)
        _init_kernel[grid](
            self.row_ass, self.col_ass, self.row_cover, self.col_cover, K, BLOCK=_BLOCK
        )
        self.zsb_flags.zero_()
        self._compress()
        self.persistent_slots.zero_()
        _step2_persistent_kernel[(self.np_step2,)](
            *self._step2_args(self.np_step2), **self._step2_options(self.np_step2)
        )
        self._step3()
        return self._read()[_F_NMATCH]

    def _classical(self) -> int:
        K = self.K
        _classical_s4_init_kernel[(triton.cdiv(K, _SMALL_BLOCK),)](
            self.col_visited, self.row_visited, K, BLOCK=_SMALL_BLOCK
        )
        self.persistent_slots.zero_()
        _classical_persistent_kernel[(self.np_classical,)](
            *self._classical_args(self.np_classical),
            **self._classical_options(self.np_classical),
        )
        _s5a_kernel[(K,)](
            self.col_visited,
            self.row_visited,
            self.row_ass,
            self.col_ass,
            self.F,
            K,
            num_warps=1,
        )
        _s5b_kernel[(K,)](
            self.row_visited, self.row_ass, self.col_ass, self.F, K, num_warps=1
        )
        self._step3()
        return self._read()[_F_NMATCH]

    def _tree(self) -> int:
        self.persistent_slots.zero_()
        _tree_persistent_kernel[(self.np_tree,)](
            *self._tree_args(self.np_tree), **self._tree_options(self.np_tree)
        )
        self._step3()
        return self._read()[_F_NMATCH]

    def _fold(self) -> None:
        # The tree duals into the slack matrix, and the zeros collected anew.
        _fold_tree_duals_kernel[(triton.cdiv(self.K2, _FULL_BLOCK),)](
            self.slack, self.rd_t, self.cd_t, self.K, self.K2, BLOCK=_FULL_BLOCK
        )
        self.tree_duals.zero_()
        self.zsb.zero_()
        self._compress()

    def solve(self, cost_in: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """Solve the float32 ``(rows, cols)`` costs; return ``(rows,)`` int64."""
        stream = torch.cuda.current_stream()
        if self.done is not None:
            stream.wait_event(self.done)
        self.ctl.zero_()
        self.stats.zero_()
        n = rows * cols
        _stats_kernel[(triton.cdiv(n, 1024),)](
            cost_in, self.stats, self.F, n, BLOCK=1024
        )
        _square_kernel[(triton.cdiv(self.K2, 1024),)](
            cost_in,
            self.slack,
            self.stats,
            self.F,
            rows,
            cols,
            self.K,
            BLOCK=1024,
            enable_fp_fusion=False,
        )
        nmatch = self._initial()
        # The matches the previous iteration added decide the path:
        # classical after more than one, tree otherwise.
        gain = nmatch
        last = None
        tree_ready = False
        iteration = 0
        while nmatch < self.K:
            iteration += 1
            if iteration > self.max_iterations:
                msg = "hybrid: outer iteration limit exceeded"
                raise RuntimeError(msg)
            if gain > 1:
                if last == "tree":
                    self._fold()
                matched = self._classical()
                last = "classical"
            else:
                if not tree_ready:
                    self.tree_duals.zero_()
                    tree_ready = True
                matched = self._tree()
                last = "tree"
            gain = matched - nmatch
            nmatch = matched
        out = torch.empty(rows, dtype=torch.long, device=cost_in.device)
        _output_kernel[(triton.cdiv(rows, 1024),)](
            self.col_ass, cost_in, out, rows, cols, BLOCK=1024
        )
        if self.done is None:
            self.done = torch.cuda.Event()
        self.done.record(stream)
        return out


_WORKSPACES: WorkspaceCache[_Workspace] = WorkspaceCache(_Workspace)


def hybrid(cost: torch.Tensor) -> torch.Tensor:
    """
    Solve one ``(rows, cols)`` assignment problem on its CUDA device.

    Returns ``(rows,)`` int64: the column of each row, or ``-1`` for a row
    left unmatched, matched to a padding column, or matched along a
    forbidden (``+inf``) pair. Any floating dtype is accepted and converted
    to float32 first. NaN and ``-inf`` raise ``RuntimeError``, as do a cost
    range too large for a finite sentinel, a non-positive slack minimum in
    the dual update of the classical path, an iteration limit, and a call
    inside CUDA graph capture, since the solver reads the match count back
    to the host after each pass. Concurrent calls from several threads are
    safe: a call holds its workspace for the whole solve.
    """
    if cost.device.type != "cuda":
        msg = "hybrid: cost must be a CUDA tensor"
        raise RuntimeError(msg)
    if cost.dim() != 2:
        msg = "hybrid: cost must be 2-dimensional"
        raise RuntimeError(msg)
    rows, cols = cost.shape
    with torch.cuda.device(cost.device):
        if rows == 0 or cols == 0:
            return torch.full((rows,), -1, dtype=torch.long, device=cost.device)
        check_not_capturing("hybrid")
        cost_in = cost.to(torch.float32).contiguous()
        ws = _WORKSPACES.get(max(rows, cols), cost.device)
        with ws.lock:
            return ws.solve(cost_in, rows, cols)
