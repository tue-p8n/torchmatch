"""
Triton backend of the shortest-augmenting-path (Jonker-Volgenant) solver.

One Triton program solves one problem of a batch. The rows are augmented
one at a time, as in every JV solver; within each step of the
shortest-path search, the program updates and scans all columns at once
as one vector. The duals, the assignment, and the search state stay in
registers, so the kernel needs no workspace and no barriers.

The problem size is a runtime argument; only the power-of-two column
block (``BLOCK``) is a compile-time constant, so one compiled kernel
serves every problem of up to ``BLOCK`` columns.

The wrapper applies the same input semantics as the CPU solvers:
NaN and ``-inf`` are rejected, ``+inf`` marks a forbidden pair and is
replaced by a finite sentinel (one per problem) that makes the solver
maximize the number of allowed matches first, and a row matched along a
forbidden pair comes back as ``-1``. Tall problems (more rows than
columns) are solved transposed, so the kernel always sees
``rows <= columns``.

The kernel itself never raises: it flags a problem with NaN, ``-inf``, or a
sentinel that overflows, skips its solve, and returns ``-1`` for each of
its rows. The host reads these flags once after the launch and raises,
unless the caller asks it not to (``check=False``), as the registered ops do
inside ``torch.compile`` tracing and CUDA graph capture, where a host read
is impossible.

This module imports Triton at import time; the rest of the package
imports it lazily, so that a missing Triton only disables this backend.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from torchmatch.assignment._validate import check_flags

__all__ = ["MAX_COLUMNS", "check_flags", "jonker_batch", "jonker_single", "launch"]

#: Largest supported side of a problem: one program holds a row of this
#: many columns in registers.
MAX_COLUMNS = 1 << 15

# From this column block on, the column selection is one fused reduction.
_FUSED_FROM = tl.constexpr(1024)


@triton.jit
def _lexicographic_min(value_a, key_a, value_b, key_b):
    take_a = (value_a < value_b) | ((value_a == value_b) & (key_a < key_b))
    return tl.where(take_a, value_a, value_b), tl.where(take_a, key_a, key_b)


@triton.jit
def _jonker_kernel(
    cost_ptr,
    flags_ptr,
    side,
    out_ptr,
    n_rows,
    n_cols,
    stride_problem: tl.int64,
    stride_row: tl.int64,
    stride_col: tl.int64,
    TALL: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_F64: tl.constexpr,
):
    problem = tl.program_id(0).to(tl.int64)
    cost_ptr += problem * stride_problem
    lane = tl.arange(0, BLOCK)
    lane64 = lane.to(tl.int64)
    is_col = lane < n_cols
    is_row = lane < n_rows
    inf = float("inf")
    # The solver works in float64 for float64 costs and in float32
    # otherwise, and reads +inf as the sentinel lo + (side + 1) * (hi - lo + 1)
    # of this problem's finite range [lo, hi] with 0. The same pass counts
    # NaN and -inf entries.
    dtype = tl.float64 if IS_F64 else tl.float32
    # Accumulated per lane, then reduced once.
    lo_lanes = tl.zeros((BLOCK,), dtype)
    hi_lanes = tl.zeros((BLOCK,), dtype)
    nan_lanes = tl.zeros((BLOCK,), tl.int32)
    neg_lanes = tl.zeros((BLOCK,), tl.int32)
    scan = 0
    while scan < n_rows:
        x = tl.load(
            cost_ptr + scan * stride_row + lane64 * stride_col, mask=is_col, other=0
        ).to(dtype)
        finite = (x == x) & (tl.abs(x) != inf)
        lo_lanes = tl.minimum(lo_lanes, tl.where(finite, x, 0))
        hi_lanes = tl.maximum(hi_lanes, tl.where(finite, x, 0))
        nan_lanes += (x != x).to(tl.int32)
        neg_lanes += (x == -inf).to(tl.int32)
        scan += 1
    lo = tl.min(lo_lanes, axis=0)
    hi = tl.max(hi_lanes, axis=0)
    bad_nan = tl.sum(nan_lanes, axis=0)
    bad_neg = tl.sum(neg_lanes, axis=0)
    # Multiplied in the solver dtype; `side` may be a compile-time 1.
    sentinel = lo + (hi - lo + 1) * (side + 1)
    overflow = (sentinel == inf).to(tl.int32)
    bad = overflow
    tl.store(flags_ptr + problem * 3, bad_nan)
    tl.store(flags_ptr + problem * 3 + 1, bad_neg)
    # An invalid problem is not solved: each of its rows comes back as -1.
    valid = (bad_nan == 0) & (bad_neg == 0) & (overflow == 0)
    n_solve = tl.where(valid, n_rows, 0)

    # Duals and assignment, indexed by row (u, col4row) or column (v, row4col).
    zero = sentinel * 0
    u = tl.zeros((BLOCK,), dtype)
    v = tl.zeros((BLOCK,), dtype)
    col4row = tl.full((BLOCK,), -1, tl.int32)
    row4col = tl.full((BLOCK,), -1, tl.int32)

    current = 0
    while current < n_solve:
        shortest = tl.full((BLOCK,), inf, dtype)
        path = tl.full((BLOCK,), -1, tl.int32)
        scanned_cols = lane < 0
        scanned_rows = lane < 0
        # Distance at which each scanned row entered the search tree,
        # that is, ``shortest`` of the column it was matched to.
        entered = tl.zeros((BLOCK,), dtype)
        min_value = zero
        row = current
        sink = -1
        searching = True
        while searching:
            scanned_rows = scanned_rows | (lane == row)
            u_row = tl.sum(tl.where(lane == row, u, 0), axis=0)
            open_cols = is_col & ~scanned_cols
            c = tl.load(
                cost_ptr + row * stride_row + lane64 * stride_col, mask=open_cols
            ).to(dtype)
            c = tl.where(c == inf, sentinel, c)
            reduced = min_value - u_row + c - v
            improved = open_cols & (reduced < shortest)
            shortest = tl.where(improved, reduced, shortest)
            path = tl.where(improved, row, path)

            # The cheapest open column; among ties, an unmatched one (which
            # ends the search), then the lowest index. Across several warps,
            # one fused reduction is faster; within one warp, two plain ones.
            if BLOCK >= _FUSED_FROM:
                priority = tl.where(
                    open_cols, tl.where(row4col == -1, 0, BLOCK) + lane, 2 * BLOCK
                )
                lowest, selected_key = tl.reduce(
                    (tl.where(open_cols, shortest, inf), priority),
                    0,
                    _lexicographic_min,
                )
            else:
                lowest = tl.min(tl.where(open_cols, shortest, inf), axis=0)
                tied = open_cols & (shortest == lowest)
                key = tl.where(
                    tied, tl.where(row4col == -1, 0, BLOCK) + lane, 2 * BLOCK
                )
                selected_key = tl.min(key, axis=0)
            step_ok = (lowest < inf) & (lowest > -inf) & (selected_key < 2 * BLOCK)
            bad = tl.where(step_ok, bad, 1)
            valid = valid & step_ok
            column = selected_key % BLOCK
            owner = tl.max(tl.where(lane == column, row4col, -1), axis=0)

            scanned_cols = tl.where(
                step_ok, scanned_cols | (lane == column), scanned_cols
            )
            min_value = tl.where(step_ok, lowest, min_value)
            through_match = (owner != -1) & step_ok
            entered = tl.where(
                through_match, tl.where(lane == owner, lowest, entered), entered
            )
            sink = tl.where((owner == -1) & step_ok, column, sink)
            row = tl.where(through_match, owner, row)
            searching = through_match

        # With +inf read as the sentinel, every finite search ends at a free
        # column: each step closes one column, and rows never outnumber columns.
        if valid:
            # Dual update over the search tree.
            u = tl.where(lane == current, u + min_value, u)
            update_rows = is_row & scanned_rows & (lane != current)
            u = tl.where(update_rows, u + min_value - entered, u)
            v = tl.where(is_col & scanned_cols, v - (min_value - shortest), v)

            # Augment along the path from the sink back to the current row.
            # A path ends at the current row; the walk also stops where a path
            # breaks off, so that it ends on any input.
            column = sink
            augmenting = column >= 0
            while augmenting:
                row = tl.max(tl.where(lane == column, path, -1), axis=0)
                previous = tl.max(tl.where(lane == row, col4row, -1), axis=0)
                row4col = tl.where(lane == column, row, row4col)
                col4row = tl.where(lane == row, column, col4row)
                column = previous
                augmenting = (row != current) & (row >= 0) & (column >= 0)
        current = tl.where(valid, current + 1, n_solve)

    tl.store(flags_ptr + problem * 3 + 2, bad)

    # The caller's row-to-column result, with matches along a forbidden
    # (+inf) pair unmatched. A tall problem was solved transposed: its
    # caller's rows are the columns here.
    if TALL:
        matched = tl.where(valid, is_col & (row4col >= 0), lane < 0)
        picked = tl.load(
            cost_ptr + row4col.to(tl.int64) * stride_row + lane64 * stride_col,
            mask=matched,
        )
        result = tl.where(matched & (picked != inf), row4col, -1)
        tl.store(out_ptr + problem * n_cols + lane64, result.to(tl.int64), mask=is_col)
    else:
        matched = tl.where(valid, is_row & (col4row >= 0), lane < 0)
        picked = tl.load(
            cost_ptr + lane64 * stride_row + col4row.to(tl.int64) * stride_col,
            mask=matched,
        )
        result = tl.where(matched & (picked != inf), col4row, -1)
        tl.store(out_ptr + problem * n_rows + lane64, result.to(tl.int64), mask=is_row)


def _num_warps(block: int) -> int:
    # One warp below 512 columns, where cross-warp reductions would
    # dominate; from there, about 4 lanes of each vector per thread.
    if block < 512:
        return 1
    return min(16, block // 128)


def _validate(costs: torch.Tensor) -> None:
    if costs.dim() != 3:
        msg = f"costs must be 3D (B, N, M), got {costs.dim()}D"
        raise ValueError(msg)
    if not costs.is_floating_point():
        msg = f"costs must be floating point, got {costs.dtype}"
        raise ValueError(msg)


def launch(
    costs: torch.Tensor, *, traced: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Launch the solver on a batch ``(B, N, M)``; return ``(out, flags)``.

    ``flags`` is ``(B, 3)`` int32 (NaN count, ``-inf`` count, overflow) for
    :func:`check_flags`, or ``None`` for an empty batch. With ``traced``,
    the kernel is launched through :func:`torch.library.wrap_triton`, so
    that dispatcher-based tracing records it in the graph.
    """
    _validate(costs)
    batch, n, m = costs.shape
    if batch == 0 or n == 0 or m == 0:
        return torch.full((batch, n), -1, dtype=torch.long, device=costs.device), None
    if max(n, m) > MAX_COLUMNS:
        msg = f"jonker (Triton) supports sides up to {MAX_COLUMNS}, got {n} x {m}"
        raise ValueError(msg)

    flags = torch.empty((batch, 3), dtype=torch.int32, device=costs.device)
    # Tall problems are solved transposed, through the strides.
    tall = n > m
    view = costs.transpose(1, 2) if tall else costs
    rows, cols = view.shape[1:]
    out = torch.empty((batch, n), dtype=torch.long, device=costs.device)
    block = triton.next_power_of_2(int(cols))
    kernel = torch.library.wrap_triton(_jonker_kernel) if traced else _jonker_kernel
    kernel[(batch,)](
        view,
        flags,
        max(n, m),
        out,
        rows,
        cols,
        *view.stride(),
        TALL=tall,
        BLOCK=block,
        IS_F64=costs.dtype == torch.float64,
        num_warps=_num_warps(block),
    )
    return out, flags


def jonker_batch(costs: torch.Tensor, *, check: bool = True) -> torch.Tensor:
    """
    Solve a batch ``(B, N, M)`` of assignment problems on its device.

    Returns ``(B, N)`` int64: the column of each row, or ``-1`` for a row
    left unmatched or matched along a forbidden (``+inf``) pair.
    The costs are read in place, in any floating dtype and layout;
    the solver works in float64 for float64 costs and in float32 otherwise.
    One kernel runs; each problem has its own sentinel. With ``check``, the
    host reads each problem's NaN, ``-inf``, and overflow flags once, after
    the launch, and raises on any of them; without it, an invalid problem
    returns ``-1`` for every row.
    """
    out, flags = launch(costs)
    if check and flags is not None:
        check_flags(flags)
    return out


def jonker_single(cost: torch.Tensor, *, check: bool = True) -> torch.Tensor:
    """Solve one ``(N, M)`` problem; see :func:`jonker_batch`."""
    if cost.dim() != 2:
        msg = f"cost must be 2D (N, M), got {cost.dim()}D"
        raise ValueError(msg)
    return jonker_batch(cost.unsqueeze(0), check=check)[0]
