"""
Persistent Triton solver of the tree-augmentation (Lawler) Hungarian method.

Each outer iteration grows the equality-subgraph search tree from every
free row at once, breadth first, and then augments along every
vertex-disjoint augmenting path the tree contains. The steps are:

0. row and column reduction,
1. initial assignment along zero reduced costs,
2. cover the assigned rows and reset the search tree (done once every
   row is covered),
3. cover and expand: repeatedly collect the active rows and scan every
   column against them, until no row is active,
4. reverse traversal from each reached free column, then augmentation
   from each tree root,
5. dual update by half the smallest uncovered slack, then back to 3.

Steps 0 and 1 are separate launches; steps 2 to 5 and the decisions between
them run in one cooperative launch, whose programs meet at device-wide
barriers and follow the same state sequence, decided from flags read after a
barrier. One-program steps (compactions, the dual-update minimum) run on
program 0 while the others wait. Every vertex is handled by its own lane.

Every minimum (reduction, slack, dual update) starts at ``+inf``, so that it
holds the true minimum for any finite cost range. The step machine has a
step limit, every pointer walk a step limit, and every barrier a spin limit;
hitting one raises instead of hanging. The launch is cooperative, so a grid
whose programs cannot all be resident at once fails to launch instead of
deadlocking at a barrier.

The costs are float64, row major, and padded to a square of side
``K = max(rows, cols)``. The wrapper applies the usual input semantics: NaN
and ``-inf`` are rejected, ``+inf`` marks a forbidden pair and is replaced
by a finite sentinel that makes the solver maximize the number of allowed
matches first, padding cells take the sentinel too, and a row matched along
a forbidden pair or to a padding column comes back as ``-1``.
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
    resident_programs,
)

__all__ = ["lawler"]

#: Slack tolerance: a reduced cost in ``(-EPS_TIGHT, EPS_TIGHT)`` is zero.
EPS_TIGHT = 1e-8

# Vertex states of the search tree.
DORMANT = 0
ACTIVE = 1
VISITED = 2
REVERSE = 3
AUGMENT = 4

# All solver state lives in three packed buffers:
#
# * ``ist``: int32, ``_ISLOTS`` arrays of K (assignments, locks, covers,
#   vertex states, tree links, and two compacted index lists),
# * ``fst``: float64, the row and column duals, the column slack, and theta,
# * ``flags``: int32 counters and flags the kernels and the host read.
#
# Every compaction runs on the device in one program, in ascending index
# order, and writes its size to ``flags``.

# Slots of ``ist``.
RA, CA, RL, CL, RC, CC, RV, CV, RP, RCH, CP, CCH, LA, LB = range(14)
_ISLOTS = 14
# Slots of ``fst``; theta is the single element after the three arrays.
RD, CD, SL = range(3)
# Slots of ``flags``.
(
    F_GOTO,
    F_WALK,
    F_COUNT,
    F_ROUND,
    F_TOTAL,
    F_NREACH,
    F_NROOT,
    F_BAR,
    F_CAP,
    F_TIMEOUT,
) = range(10)
_NFLAGS = 16

_RA = tl.constexpr(RA)
_CA = tl.constexpr(CA)
_RL = tl.constexpr(RL)
_CL = tl.constexpr(CL)
_RC = tl.constexpr(RC)
_CC = tl.constexpr(CC)
_RV = tl.constexpr(RV)
_CV = tl.constexpr(CV)
_RP = tl.constexpr(RP)
_RCH = tl.constexpr(RCH)
_CP = tl.constexpr(CP)
_CCH = tl.constexpr(CCH)
_LA = tl.constexpr(LA)
_LB = tl.constexpr(LB)
_RD = tl.constexpr(RD)
_CD = tl.constexpr(CD)
_SL = tl.constexpr(SL)
_F_GOTO = tl.constexpr(F_GOTO)
_F_WALK = tl.constexpr(F_WALK)
_F_COUNT = tl.constexpr(F_COUNT)
_F_ROUND = tl.constexpr(F_ROUND)
_F_TOTAL = tl.constexpr(F_TOTAL)
_F_NREACH = tl.constexpr(F_NREACH)
_F_NROOT = tl.constexpr(F_NROOT)
_F_BAR = tl.constexpr(F_BAR)
_F_CAP = tl.constexpr(F_CAP)
_F_TIMEOUT = tl.constexpr(F_TIMEOUT)
_S_DORMANT = tl.constexpr(DORMANT)
_S_ACTIVE = tl.constexpr(ACTIVE)
_S_VISITED = tl.constexpr(VISITED)
_S_REVERSE = tl.constexpr(REVERSE)
_S_AUGMENT = tl.constexpr(AUGMENT)
# Start value of every minimum: +inf holds the true minimum for any finite
# cost range, where a finite start value would cap the minima of large costs
# and make an unreached column look tight without a parent.
_START = tl.constexpr(float("inf"))
# Spins at a device-wide barrier before it gives up and flags an error.
_SPIN_CAP = tl.constexpr(1 << 22)

_BLOCK = 128
_CHUNK = 1024


@triton.jit
def _near_zero(x, eps):
    return (x > -eps) & (x < eps)


@triton.jit
def _row_reduction(cost_ptr, row_dual_ptr, n, START: tl.constexpr, BLOCK: tl.constexpr):
    # One lane per row: the smallest cost of the row.
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    is_row = rows < n
    offsets = rows.to(tl.int64) * n
    lowest = tl.full((BLOCK,), START, tl.float64)
    col = 0
    while col < n:
        value = tl.load(cost_ptr + offsets + col, mask=is_row, other=START)
        lowest = tl.where(value < lowest, value, lowest)
        col += 1
    tl.store(row_dual_ptr + rows, lowest, mask=is_row)


@triton.jit
def _column_reduction(
    cost_ptr, row_dual_ptr, col_dual_ptr, n, START: tl.constexpr, BLOCK: tl.constexpr
):
    # One lane per column: the smallest row-reduced cost.
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    is_col = cols < n
    lowest = tl.full((BLOCK,), START, tl.float64)
    row = 0
    while row < n:
        u = tl.load(row_dual_ptr + row)
        value = (
            tl.load(cost_ptr + row.to(tl.int64) * n + cols, mask=is_col, other=START)
            - u
        )
        lowest = tl.where(value < lowest, value, lowest)
        row += 1
    tl.store(col_dual_ptr + cols, lowest, mask=is_col)


@triton.jit
def _initial_assignment(
    cost_ptr,
    row_dual_ptr,
    col_dual_ptr,
    row_assign_ptr,
    col_assign_ptr,
    row_lock_ptr,
    col_lock_ptr,
    n,
    eps,
    BLOCK: tl.constexpr,
):
    # One lane per column walks the rows in order and claims the first row
    # with a zero reduced cost whose lock it wins; a column stops once it
    # holds a row.
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    is_col = cols < n
    v = tl.load(col_dual_ptr + cols, mask=is_col, other=0.0)
    locked = tl.load(col_lock_ptr + cols, mask=is_col, other=1) == 1
    row = 0
    while (row < n) & (tl.sum((~locked).to(tl.int32), axis=0) > 0):
        u = tl.load(row_dual_ptr + row)
        c = tl.load(cost_ptr + row.to(tl.int64) * n + cols, mask=is_col, other=0.0)
        eligible = ~locked & _near_zero(c - u - v, eps)
        # The lock only holds 0 or 1, so a lane that compares against 2
        # leaves it unchanged.
        lock = row_lock_ptr + row + cols * 0
        old = tl.atomic_cas(
            lock, tl.where(eligible, 0, 2), tl.full((BLOCK,), 1, tl.int32)
        )
        won = eligible & (old == 0)
        tl.store(row_assign_ptr + row + cols * 0, cols, mask=won)
        tl.store(col_assign_ptr + cols, tl.full((BLOCK,), 0, tl.int32) + row, mask=won)
        tl.store(col_lock_ptr + cols, tl.full((BLOCK,), 1, tl.int32), mask=won)
        locked = locked | won
        row += 1


@triton.jit
def _h_setup(ist, n, pid, nprog, BLOCK: tl.constexpr):
    # Step 1 resets: no assignments, no locks.
    tile = pid
    while tile * BLOCK < n:
        idx = tile * BLOCK + tl.arange(0, BLOCK)
        m = idx < n
        minus = tl.full((BLOCK,), -1, tl.int32)
        zero = tl.zeros((BLOCK,), tl.int32)
        tl.store(ist + _RA * n + idx, minus, mask=m)
        tl.store(ist + _CA * n + idx, minus, mask=m)
        tl.store(ist + _RL * n + idx, zero, mask=m)
        tl.store(ist + _CL * n + idx, zero, mask=m)
        tile += nprog


@triton.jit
def _h_step2(ist, fst, flags, n, pid, nprog, BLOCK: tl.constexpr):
    # Step 2: cover the assigned rows, reset the search tree, and make the
    # free rows its active roots; also opens step 3 (flag and counters).
    if pid == 0:
        tl.store(flags + _F_GOTO, 0)
        tl.store(flags + _F_ROUND, 0)
        tl.store(flags + _F_TOTAL, 0)
    tile = pid
    while tile * BLOCK < n:
        idx = tile * BLOCK + tl.arange(0, BLOCK)
        m = idx < n
        minus = tl.full((BLOCK,), -1, tl.int32)
        zero = tl.zeros((BLOCK,), tl.int32)
        free = tl.load(ist + _RA * n + idx, mask=m, other=0) == -1
        tl.store(ist + _RC * n + idx, tl.where(free, 0, 1), mask=m)
        tl.store(ist + _CC * n + idx, zero, mask=m)
        tl.store(ist + _RV * n + idx, tl.where(free, _S_ACTIVE, _S_DORMANT), mask=m)
        tl.store(ist + _CV * n + idx, zero + _S_DORMANT, mask=m)
        tl.store(ist + _RP * n + idx, minus, mask=m)
        tl.store(ist + _RCH * n + idx, minus, mask=m)
        tl.store(ist + _CP * n + idx, minus, mask=m)
        tl.store(ist + _CCH * n + idx, minus, mask=m)
        tl.store(fst + _SL * n + idx, tl.full((BLOCK,), _START, tl.float64), mask=m)
        tile += nprog


@triton.jit
def _h_compact_active(ist, flags, n, CHUNK: tl.constexpr):
    # One program: list the active rows in ascending order and mark them
    # visited; record the count, the round, and the running total.
    base = n * 0
    start = n * 0
    while start < n:
        idx = start + tl.arange(0, CHUNK)
        m = idx < n
        state = tl.load(ist + _RV * n + idx, mask=m, other=0)
        act = m & (state == _S_ACTIVE)
        a = act.to(tl.int32)
        pos = base + tl.cumsum(a, 0) - 1
        tl.store(ist + _LA * n + pos, idx, mask=act)
        tl.store(ist + _RV * n + idx, tl.full((CHUNK,), _S_VISITED, tl.int32), mask=act)
        base += tl.sum(a, 0)
        start += CHUNK
    tl.store(flags + _F_COUNT, base)
    tl.store(flags + _F_ROUND, tl.load(flags + _F_ROUND, volatile=True) + 1)
    tl.store(flags + _F_TOTAL, tl.load(flags + _F_TOTAL, volatile=True) + base)


@triton.jit
def _h_compact_marked(
    ist,
    flags,
    n,
    SRC: tl.constexpr,
    DST: tl.constexpr,
    SLOT: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # One program: list the vertices in state REVERSE or AUGMENT.
    base = n * 0
    start = n * 0
    while start < n:
        idx = start + tl.arange(0, CHUNK)
        m = idx < n
        state = tl.load(ist + SRC * n + idx, mask=m, other=0)
        hit = m & ((state == _S_REVERSE) | (state == _S_AUGMENT))
        a = hit.to(tl.int32)
        pos = base + tl.cumsum(a, 0) - 1
        tl.store(ist + DST * n + pos, idx, mask=hit)
        base += tl.sum(a, 0)
        start += CHUNK
    tl.store(flags + SLOT, base)


@triton.jit
def _h_cover(cost, ist, fst, flags, n, eps, pid, nprog, BLOCK: tl.constexpr):
    # Step 3 cover and expand over the listed active rows, one lane per
    # column, columns in tiles. Each lane scans the active rows in order. A
    # strictly smaller slack takes over the column's parent. On a zero
    # slack, an assigned column is covered, which uncovers its row and
    # activates it for the next round; a free column ends an augmenting path.
    count = tl.load(flags + _F_COUNT, volatile=True)
    tile = pid
    while (tile * BLOCK < n) & (count > 0):
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        is_col = cols < n
        v = tl.load(fst + _CD * n + cols, mask=is_col, other=0.0)
        next_row = tl.load(ist + _CA * n + cols, mask=is_col, other=-1)
        covered = tl.load(ist + _CC * n + cols, mask=is_col, other=1)
        slack = tl.load(fst + _SL * n + cols, mask=is_col, other=0.0)
        parent = tl.load(ist + _CP * n + cols, mask=is_col, other=-1)
        newly_covered = cols < 0
        reached_free = cols < 0
        j = 0
        while j < count:
            row = tl.load(ist + _LA * n + j)
            u = tl.load(fst + _RD * n + row)
            c = tl.load(cost + row.to(tl.int64) * n + cols, mask=is_col, other=0.0)
            value = c - u - v
            open_ = is_col & (next_row != row) & (covered == 0)
            better = open_ & (value < slack)
            slack = tl.where(better, value, slack)
            parent = tl.where(better, row, parent)
            zero = open_ & _near_zero(slack, eps)
            cover = zero & (next_row != -1)
            covered = tl.where(cover, 1, covered)
            newly_covered = newly_covered | cover
            reached_free = reached_free | (zero & (next_row == -1))
            j += 1
        tl.store(fst + _SL * n + cols, slack, mask=is_col)
        tl.store(ist + _CP * n + cols, parent, mask=is_col)
        tl.store(ist + _CC * n + cols, covered, mask=is_col)
        # Each column has its own assigned row, so these writes never collide.
        tl.store(ist + _RP * n + next_row, cols, mask=newly_covered)
        tl.store(
            ist + _RC * n + next_row, tl.zeros((BLOCK,), tl.int32), mask=newly_covered
        )
        state = tl.load(ist + _RV * n + next_row, mask=newly_covered, other=_S_VISITED)
        tl.store(
            ist + _RV * n + next_row,
            tl.full((BLOCK,), _S_ACTIVE, tl.int32),
            mask=newly_covered & (state != _S_VISITED),
        )
        tl.store(
            ist + _CV * n + cols,
            tl.full((BLOCK,), _S_REVERSE, tl.int32),
            mask=reached_free,
        )
        if tl.max(reached_free.to(tl.int32), axis=0) > 0:
            tl.store(flags + _F_GOTO, 1)
        tile += nprog


@triton.jit
def _h_reverse(ist, flags, n, max_walk, pid, nprog, BLOCK: tl.constexpr):
    # Step 4 reverse traversal: one lane per listed reached free column walks
    # up to the tree root, linking each vertex to its child on the path; the
    # root is marked for augmentation. Paths that share a prefix overwrite
    # each other's links there, and any one of them may remain.
    count = tl.load(flags + _F_NREACH, volatile=True)
    tile = pid
    while tile * BLOCK < count:
        lane = tile * BLOCK + tl.arange(0, BLOCK)
        valid = lane < count
        col = tl.load(ist + _LA * n + lane, mask=valid, other=-1)
        row = tl.full((BLOCK,), -1, tl.int32)
        walking = valid & (col != -1)
        steps = 0
        while (tl.max(walking.to(tl.int32), axis=0) > 0) & (steps < max_walk):
            tl.store(ist + _CCH * n + col, row, mask=walking)
            up_row = tl.load(ist + _CP * n + col, mask=walking, other=-1)
            row = tl.where(walking, up_row, row)
            walking = walking & (row != -1)
            tl.store(ist + _RCH * n + row, col, mask=walking)
            up_col = tl.load(ist + _RP * n + row, mask=walking, other=-1)
            col = tl.where(walking, up_col, col)
            walking = walking & (col != -1)
            steps += 1
        tl.store(
            ist + _RV * n + row,
            tl.full((BLOCK,), _S_AUGMENT, tl.int32),
            mask=valid & (row != -1),
        )
        if tl.max(walking.to(tl.int32), axis=0) > 0:
            tl.store(flags + _F_WALK, 1)
        tile += nprog


@triton.jit
def _h_augment(ist, flags, n, max_walk, pid, nprog, BLOCK: tl.constexpr):
    # Step 4 augmentation: one lane per listed tree root walks down its path
    # and flips the assignment of every edge along it.
    count = tl.load(flags + _F_NROOT, volatile=True)
    tile = pid
    while tile * BLOCK < count:
        lane = tile * BLOCK + tl.arange(0, BLOCK)
        valid = lane < count
        row = tl.load(ist + _LB * n + lane, mask=valid, other=-1)
        walking = valid & (row != -1)
        steps = 0
        while (tl.max(walking.to(tl.int32), axis=0) > 0) & (steps < max_walk):
            col = tl.load(ist + _RCH * n + row, mask=walking, other=-1)
            tl.store(ist + _RA * n + row, col, mask=walking)
            walking = walking & (col != -1)
            tl.store(ist + _CA * n + col, row, mask=walking)
            down = tl.load(ist + _CCH * n + col, mask=walking, other=-1)
            row = tl.where(walking, down, row)
            walking = walking & (row != -1)
            steps += 1
        if tl.max(walking.to(tl.int32), axis=0) > 0:
            tl.store(flags + _F_WALK, 1)
        tile += nprog


@triton.jit
def _h_theta(ist, fst, n, BLOCK: tl.constexpr):
    # One program: theta = half the smallest uncovered slack.
    lane = tl.arange(0, BLOCK)
    lowest = tl.full((BLOCK,), _START, tl.float64)
    start = n * 0
    while start < n:
        cols = start + lane
        is_col = cols < n
        cover = tl.load(ist + _CC * n + cols, mask=is_col, other=1)
        slack = tl.load(fst + _SL * n + cols, mask=is_col, other=_START)
        lowest = tl.where((cover == 0) & (slack < lowest), slack, lowest)
        start += BLOCK
    tl.store(fst + 3 * n, tl.min(lowest, axis=0) / 2.0)


@triton.jit
def _h_dual(ist, fst, flags, n, eps, pid, nprog, BLOCK: tl.constexpr):
    # Step 5 dual update: uncovered rows and columns both move by theta, so
    # an uncovered pair loses twice theta of slack; a column whose slack
    # reaches zero reactivates its parent row. Also opens step 3.
    if pid == 0:
        tl.store(flags + _F_GOTO, 0)
        tl.store(flags + _F_ROUND, 0)
    theta = tl.load(fst + 3 * n, volatile=True)
    tile = pid
    while tile * BLOCK < n:
        ids = tile * BLOCK + tl.arange(0, BLOCK)
        valid = ids < n
        row_cover = tl.load(ist + _RC * n + ids, mask=valid, other=-1)
        col_cover = tl.load(ist + _CC * n + ids, mask=valid, other=-1)
        u = tl.load(fst + _RD * n + ids, mask=valid, other=0.0)
        tl.store(
            fst + _RD * n + ids,
            tl.where(row_cover == 0, u + theta, u - theta),
            mask=valid,
        )
        v = tl.load(fst + _CD * n + ids, mask=valid, other=0.0)
        tl.store(
            fst + _CD * n + ids,
            tl.where(col_cover == 1, v - theta, v + theta),
            mask=valid,
        )
        open_ = valid & (col_cover != 1)
        slack = tl.load(fst + _SL * n + ids, mask=open_, other=0.0) - 2 * theta
        tl.store(fst + _SL * n + ids, slack, mask=open_)
        parent = tl.load(ist + _CP * n + ids, mask=open_, other=-1)
        reached = open_ & _near_zero(slack, eps) & (parent >= 0)
        tl.store(
            ist + _RV * n + parent,
            tl.full((BLOCK,), _S_ACTIVE, tl.int32),
            mask=reached,
        )
        tile += nprog


# The sizes and tolerance are not specialized, so one compiled kernel serves
# every side and cost scale.
_DNS = ["n", "eps", "max_walk", "max_steps"]


@triton.jit(do_not_specialize=_DNS)
def _k_reduce_rows(cost, fst, n, BLOCK: tl.constexpr):
    _row_reduction(cost, fst + _RD * n, n, _START, BLOCK)


@triton.jit(do_not_specialize=_DNS)
def _k_reduce_cols(cost, fst, n, BLOCK: tl.constexpr):
    _column_reduction(cost, fst + _RD * n, fst + _CD * n, n, _START, BLOCK)


@triton.jit(do_not_specialize=_DNS)
def _k_setup(ist, n, BLOCK: tl.constexpr):
    _h_setup(ist, n, tl.program_id(0), tl.num_programs(0), BLOCK)


@triton.jit(do_not_specialize=_DNS)
def _k_initial(cost, ist, fst, n, eps, BLOCK: tl.constexpr):
    _initial_assignment(
        cost,
        fst + _RD * n,
        fst + _CD * n,
        ist + _RA * n,
        ist + _CA * n,
        ist + _RL * n,
        ist + _CL * n,
        n,
        eps,
        BLOCK,
    )


@triton.jit
def _grid_barrier(flags, nprog, passed):
    # Device-wide barrier on a monotonic arrival counter: the k-th barrier
    # of a launch completes once every program has arrived k times. Valid
    # only while every program of the grid is resident; a wait that never
    # ends flags a timeout instead of hanging.
    tl.debug_barrier()
    tl.atomic_add(flags + _F_BAR, 1, sem="release", scope="gpu")
    target = (passed + 1) * nprog
    seen = tl.atomic_add(flags + _F_BAR, 0, sem="acquire", scope="gpu")
    spins = 0
    while (seen < target) & (spins < _SPIN_CAP):
        seen = tl.atomic_add(flags + _F_BAR, 0, sem="acquire", scope="gpu")
        spins += 1
    if seen < target:
        tl.store(flags + _F_TIMEOUT, 1)
    tl.debug_barrier()
    return passed + 1


@triton.jit(do_not_specialize=_DNS)
def _k_persistent(
    cost,
    ist,
    fst,
    flags,
    n,
    eps,
    max_walk,
    max_steps: tl.int64,
    BLOCK: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # Steps 2 to 5 in one launch. Every program follows the same state
    # sequence, decided from flags read after a barrier; one-program steps
    # (compactions, theta) run on program 0 while the others wait.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    passed = n * 0
    state = n * 0 + 2
    after_step2 = n * 0
    steps = n * 0
    while state != 6:
        steps += 1
        if steps > max_steps:
            if pid == 0:
                tl.store(flags + _F_CAP, 1)
            state = n * 0 + 6
        elif tl.load(flags + _F_TIMEOUT, volatile=True) != 0:
            state = n * 0 + 6
        elif state == 2:
            _h_step2(ist, fst, flags, n, pid, nprog, BLOCK)
            passed = _grid_barrier(flags, nprog, passed)
            after_step2 = n * 0 + 1
            state = n * 0 + 3
        elif state == 3:
            if pid == 0:
                _h_compact_active(ist, flags, n, CHUNK)
            passed = _grid_barrier(flags, nprog, passed)
            count = tl.load(flags + _F_COUNT, volatile=True)
            if count > 0:
                _h_cover(cost, ist, fst, flags, n, eps, pid, nprog, BLOCK)
                passed = _grid_barrier(flags, nprog, passed)
            else:
                total = tl.load(flags + _F_TOTAL, volatile=True)
                goto = tl.load(flags + _F_GOTO, volatile=True)
                if (after_step2 != 0) & (total == 0):
                    state = n * 0 + 6
                elif goto != 0:
                    state = n * 0 + 4
                else:
                    state = n * 0 + 5
        elif state == 4:
            if pid == 0:
                _h_compact_marked(ist, flags, n, _CV, _LA, _F_NREACH, CHUNK)
            passed = _grid_barrier(flags, nprog, passed)
            _h_reverse(ist, flags, n, max_walk, pid, nprog, BLOCK)
            passed = _grid_barrier(flags, nprog, passed)
            if pid == 0:
                _h_compact_marked(ist, flags, n, _RV, _LB, _F_NROOT, CHUNK)
            passed = _grid_barrier(flags, nprog, passed)
            _h_augment(ist, flags, n, max_walk, pid, nprog, BLOCK)
            passed = _grid_barrier(flags, nprog, passed)
            if tl.load(flags + _F_WALK, volatile=True) != 0:
                state = n * 0 + 6
            else:
                state = n * 0 + 2
        else:
            if pid == 0:
                _h_theta(ist, fst, n, BLOCK)
            passed = _grid_barrier(flags, nprog, passed)
            _h_dual(ist, fst, flags, n, eps, pid, nprog, BLOCK)
            passed = _grid_barrier(flags, nprog, passed)
            after_step2 = n * 0
            state = n * 0 + 3


def _zero_tolerance(sentinel: float, side: int) -> float:
    """
    Zero tolerance scaled to the float64 rounding error of ``cost - u - v``.

    Below about 1e8 that error stays under ``EPS_TIGHT``; above, an absolute
    tolerance misses tight edges and stalls convergence.
    """
    m = abs(sentinel)
    ulp = math.nextafter(m, math.inf) - m
    return max(EPS_TIGHT, 2.0 * float(side) * ulp)


def _sentinel(cost: torch.Tensor, side: int) -> float:
    """Return the +inf sentinel of float64 costs from one read; reject NaN, -inf."""
    finite = torch.where(torch.isinf(cost), 0.0, cost)
    stats = torch.stack(
        (
            torch.isnan(cost).any().double(),
            (cost == -torch.inf).any().double(),
            finite.min(),
            finite.max(),
        )
    ).tolist()
    has_nan, has_neg_inf, lo, hi = stats
    if has_nan:
        msg = (
            "lawler: cost matrix contains NaN; use +inf for forbidden pairs, "
            "NaN signals an upstream bug"
        )
        raise RuntimeError(msg)
    if has_neg_inf:
        msg = "lawler: cost matrix contains -inf; -inf has no forbidden-edge meaning"
        raise RuntimeError(msg)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    sentinel = lo + (float(side) + 1.0) * (hi - lo + 1.0)
    if not math.isfinite(sentinel):
        msg = (
            "lawler: cost range too large for the +inf sentinel to stay finite "
            "in float64; rescale the costs"
        )
        raise RuntimeError(msg)
    return sentinel


class _Workspace:
    """Packed state and the persistent launch configuration of one (K, device)."""

    def __init__(self, n: int, device: torch.device) -> None:
        self.lock = threading.Lock()
        self.n = n
        self.device = device
        self.cost = torch.empty((n, n), dtype=torch.float64, device=device)
        self.ist = torch.empty(_ISLOTS * n, dtype=torch.int32, device=device)
        self.fst = torch.zeros(3 * n + 1, dtype=torch.float64, device=device)
        self.flags = torch.zeros(_NFLAGS, dtype=torch.int32, device=device)
        self.grid = (triton.cdiv(n, _BLOCK),)
        # A path alternates rows and columns, so it has at most K of each.
        self.max_walk = 2 * n + 2
        # Each augmentation adds a match, and between two of them each dual
        # update covers a new column or reaches a free one.
        self.max_steps = 8 * (n + 2) * (n + 2)
        # One program per multiprocessor at most, so that every program is
        # resident at once; the cooperative launch fails rather than
        # deadlocks otherwise.
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        programs = max(1, min(triton.cdiv(n, _BLOCK), sms))
        compiled = _k_persistent.warmup(
            *self._persistent_args(),
            grid=(programs,),
            BLOCK=_BLOCK,
            CHUNK=_CHUNK,
            launch_cooperative_grid=True,
        )
        self.programs = min(programs, max(1, resident_programs(compiled, device, 1)))

    def _persistent_args(self, eps: float = EPS_TIGHT) -> tuple:
        return (
            self.cost,
            self.ist,
            self.fst,
            self.flags,
            self.n,
            eps,
            self.max_walk,
            self.max_steps,
        )

    def solve(self, eps: float) -> torch.Tensor:
        """Solve the square in ``cost``; return the column of each row (int64)."""
        n, grid = self.n, self.grid
        self.flags.zero_()
        _k_reduce_rows[grid](self.cost, self.fst, n, BLOCK=_BLOCK)
        _k_reduce_cols[grid](self.cost, self.fst, n, BLOCK=_BLOCK)
        _k_setup[grid](self.ist, n, BLOCK=_BLOCK)
        _k_initial[grid](self.cost, self.ist, self.fst, n, eps, BLOCK=_BLOCK)
        _k_persistent[(self.programs,)](
            *self._persistent_args(eps),
            BLOCK=_BLOCK,
            CHUNK=_CHUNK,
            launch_cooperative_grid=True,
        )
        # Copied out before the host read, so that the copy is queued while
        # the workspace is still held.
        assignment = self.ist[RA * n : (RA + 1) * n].long()
        flags = self.flags[: F_TIMEOUT + 1].tolist()
        if flags[F_TIMEOUT]:
            msg = (
                "lawler: a device-wide barrier timed out; not every program "
                "was resident"
            )
            raise RuntimeError(msg)
        if flags[F_CAP]:
            msg = f"lawler: no convergence after {self.max_steps} steps"
            raise RuntimeError(msg)
        if flags[F_WALK]:
            msg = "lawler: an augmenting path did not end"
            raise RuntimeError(msg)
        return assignment


_WORKSPACES: WorkspaceCache[_Workspace] = WorkspaceCache(_Workspace)


def lawler(cost: torch.Tensor) -> torch.Tensor:
    """
    Solve one ``(rows, cols)`` assignment problem on its CUDA device.

    Returns ``(rows,)`` int64: the column of each row, or ``-1`` for a row
    left unmatched or matched along a forbidden (``+inf``) pair. The costs
    must be a 2-D CUDA tensor of a dtype that converts to float64; the
    solver works in float64. Raises ``RuntimeError`` on NaN or ``-inf``
    costs, on a cost range too large for a finite sentinel, on a step limit,
    and inside CUDA graph capture, since the solver reads flags back to the
    host. Concurrent calls from several threads are safe: a call holds its
    workspace for the whole solve.
    """
    if cost.device.type != "cuda":
        msg = "lawler: cost must be a CUDA tensor"
        raise RuntimeError(msg)
    if cost.dim() != 2:
        msg = "lawler: cost must be 2-dimensional"
        raise RuntimeError(msg)
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return torch.full((rows,), -1, dtype=torch.long, device=cost.device)
    with torch.cuda.device(cost.device):
        check_not_capturing("lawler")
        cost_in = cost.to(torch.float64).contiguous()
        side = max(rows, cols)
        sentinel = _sentinel(cost_in, side)
        eps = _zero_tolerance(sentinel, side)
        cost_d = torch.where(torch.isinf(cost_in), sentinel, cost_in)
        ws = _WORKSPACES.get(side, cost.device)
        with ws.lock:
            if rows != cols:
                ws.cost.fill_(sentinel)
            ws.cost[:rows, :cols] = cost_d
            assignment = ws.solve(eps)[:rows]
        matched = (assignment >= 0) & (assignment < cols)
        result = torch.where(matched, assignment, -1)
        picked = cost_in.gather(1, result.clamp(min=0).unsqueeze(1)).squeeze(1)
        return torch.where(matched & ~torch.isinf(picked), result, -1)
