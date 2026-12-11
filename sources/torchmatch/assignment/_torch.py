"""
Pure PyTorch backend of the shortest-augmenting-path (Jonker-Volgenant) solver.

The same algorithm as the Triton backend, written with tensor operations
so that it runs on any device. All problems of a batch advance together:
every tensor holds one row per problem, and a problem whose search or
augmentation has finished is masked out until the others finish too.
The Python loops run until no problem is still searching, so each step
synchronizes with the device once.

:func:`jonker_batch` runs eagerly by default. ``mode="steps"`` runs each
search and augmentation step through :func:`torch.compile`, which fuses
the step's operations but keeps the loops in Python; ``mode="loop"``
writes the loops as ``while_loop`` operators and compiles the whole solve.
"""

from __future__ import annotations

import functools
import os
import warnings
from typing import Literal

import torch
from torch._higher_order_ops import while_loop

__all__ = ["jonker_batch", "jonker_single"]


def _search_step(
    cost, u, v, row4col, shortest, path, scanned_cols, scanned_rows, entered,
    min_value, row, sink, searching,
):  # fmt: skip
    """Advance the shortest-path search of every searching problem by one column."""
    n, m = u.shape[1], v.shape[1]
    rows = torch.arange(n, device=u.device)
    cols = torch.arange(m, device=u.device)
    active = searching[:, None]
    scanned_rows = scanned_rows | ((rows == row[:, None]) & active)
    u_row = u.gather(1, row[:, None])[:, 0]
    c = cost.gather(1, row[:, None, None].expand(-1, 1, m))[:, 0]
    open_cols = ~scanned_cols
    reduced = min_value[:, None] - u_row[:, None] + c - v
    improved = open_cols & (reduced < shortest) & active
    shortest = torch.where(improved, reduced, shortest)
    path = torch.where(improved, row[:, None], path)

    inf = torch.full_like(shortest, float("inf"))
    lowest = torch.where(open_cols, shortest, inf).amin(1)
    # Among the cheapest open columns, take an unmatched one, then the lowest index.
    tied = open_cols & (shortest == lowest[:, None])
    key = torch.where(tied, torch.where(row4col == -1, 0, m) + cols, 2 * m)
    column = key.amin(1) % m
    owner = row4col.gather(1, column[:, None])[:, 0]

    scanned_cols = scanned_cols | ((cols == column[:, None]) & active)
    min_value = torch.where(searching, lowest, min_value)
    through = searching & (owner != -1)
    entered = torch.where(
        (rows == owner[:, None]) & through[:, None], lowest[:, None], entered
    )
    sink = torch.where(searching & (owner == -1), column, sink)
    row = torch.where(through, owner, row)
    return (
        shortest, path, scanned_cols, scanned_rows, entered,
        min_value, row, sink, through,
    )  # fmt: skip


def _search_steps(*args):
    """Four search steps; a step is a no-op once a problem stops searching."""
    fixed, state = args[:4], args[4:]
    for _ in range(4):
        state = _search_step(*fixed, *state)
    return state


def _augment_steps(col4row, row4col, path, column, current, augmenting):
    """Four augmentation steps; a step is a no-op once a problem is done."""
    for _ in range(4):
        col4row, row4col, column, augmenting = _augment_step(
            col4row, row4col, path, column, current, augmenting
        )
    return col4row, row4col, column, augmenting


def _augment_step(col4row, row4col, path, column, current, augmenting):
    """Move every augmenting problem one edge back along its path."""
    n, m = col4row.shape[1], row4col.shape[1]
    rows = torch.arange(n, device=col4row.device)
    cols = torch.arange(m, device=col4row.device)
    row = path.gather(1, column.clamp(min=0)[:, None])[:, 0]
    previous = col4row.gather(1, row.clamp(min=0)[:, None])[:, 0]
    active = augmenting[:, None]
    row4col = torch.where((cols == column[:, None]) & active, row[:, None], row4col)
    col4row = torch.where((rows == row[:, None]) & active, column[:, None], col4row)
    column = torch.where(augmenting, previous, column)
    # A path ends at the current row; on NaN or -inf costs (which raise
    # after the solve) it can break off, so the walk stops there too.
    return col4row, row4col, column, augmenting & (row != current) & (row >= 0)


@functools.cache
def _compiled(fn):
    return torch.compile(fn, fullgraph=True)


def _solve_wide(cost: torch.Tensor, mode: str) -> torch.Tensor:
    """Row-to-column assignment of finite ``(B, N, M)`` costs with ``N <= M``."""
    if mode == "loop":
        if torch.compiler.is_compiling():
            # Already inside a compiled region, which traces the loops itself.
            return _solve_wide_loop(cost)
        _warn_experimental()
        return _compiled(_solve_wide_loop)(cost)
    compiled = mode == "steps"
    # On a GPU, each check whether a problem still searches synchronizes;
    # compiled steps are cheap, so take several per check.
    several = compiled and cost.device.type == "cuda"
    search = (
        _compiled(_search_steps if several else _search_step)
        if compiled
        else _search_step
    )
    augment = (
        _compiled(_augment_steps if several else _augment_step)
        if compiled
        else _augment_step
    )
    batch, n, m = cost.shape
    device, dtype = cost.device, cost.dtype
    u = torch.zeros(batch, n, dtype=dtype, device=device)
    v = torch.zeros(batch, m, dtype=dtype, device=device)
    col4row = torch.full((batch, n), -1, dtype=torch.long, device=device)
    row4col = torch.full((batch, m), -1, dtype=torch.long, device=device)
    rows = torch.arange(n, device=device)
    for current in range(n):
        shortest = torch.full((batch, m), float("inf"), dtype=dtype, device=device)
        path = torch.full((batch, m), -1, dtype=torch.long, device=device)
        scanned_cols = torch.zeros(batch, m, dtype=torch.bool, device=device)
        scanned_rows = torch.zeros(batch, n, dtype=torch.bool, device=device)
        entered = torch.zeros(batch, n, dtype=dtype, device=device)
        min_value = torch.zeros(batch, dtype=dtype, device=device)
        row = torch.full((batch,), current, dtype=torch.long, device=device)
        sink = torch.full((batch,), -1, dtype=torch.long, device=device)
        searching = torch.ones(batch, dtype=torch.bool, device=device)
        while bool(searching.any()):
            (
                shortest, path, scanned_cols, scanned_rows, entered,
                min_value, row, sink, searching,
            ) = search(
                cost, u, v, row4col, shortest, path, scanned_cols, scanned_rows,
                entered, min_value, row, sink, searching,
            )  # fmt: skip

        # Dual update over each problem's search tree.
        mv = min_value[:, None]
        u = torch.where(rows == current, u + mv, u)
        u = torch.where(scanned_rows & (rows != current), u + mv - entered, u)
        v = torch.where(scanned_cols, v - (mv - shortest), v)

        column = sink
        augmenting = sink != -1
        # A tensor, so that a compiled step serves every row.
        index = torch.full((), current, dtype=torch.long, device=device)
        while bool(augmenting.any()):
            col4row, row4col, column, augmenting = augment(
                col4row, row4col, path, column, index, augmenting
            )
    return col4row


def _solve_wide_loop(cost: torch.Tensor) -> torch.Tensor:
    """:func:`_solve_wide` with every loop as a ``while_loop``, compilable whole."""
    batch, n, m = cost.shape
    device, dtype = cost.device, cost.dtype
    rows = torch.arange(n, device=device)

    def search_cond(*state):
        return state[-1].any()

    def augment_cond(col4row, row4col, column, augmenting):
        return augmenting.any()

    def row_cond(current, u, v, col4row, row4col):
        return current < n

    def row_body(current, u, v, col4row, row4col):
        def search_body(*state):
            if cost.device.type == "cuda":
                return _search_steps(cost, u, v, row4col, *state)
            return _search_step(cost, u, v, row4col, *state)

        state = (
            torch.full((batch, m), float("inf"), dtype=dtype, device=device),
            torch.full((batch, m), -1, dtype=torch.long, device=device),
            torch.zeros(batch, m, dtype=torch.bool, device=device),
            torch.zeros(batch, n, dtype=torch.bool, device=device),
            torch.zeros(batch, n, dtype=dtype, device=device),
            torch.zeros(batch, dtype=dtype, device=device),
            current.expand(batch).clone(),
            torch.full((batch,), -1, dtype=torch.long, device=device),
            torch.ones(batch, dtype=torch.bool, device=device),
        )
        (
            shortest, path, scanned_cols, scanned_rows, entered,
            min_value, _, sink, _,
        ) = while_loop(search_cond, search_body, state)  # fmt: skip

        mv = min_value[:, None]
        u = torch.where(rows == current, u + mv, u)
        u = torch.where(scanned_rows & (rows != current), u + mv - entered, u)
        v = torch.where(scanned_cols, v - (mv - shortest), v)

        def augment_body(col4row, row4col, column, augmenting):
            steps = _augment_steps if cost.device.type == "cuda" else _augment_step
            return steps(col4row, row4col, path, column, current, augmenting)

        col4row, row4col, _, _ = while_loop(
            augment_cond, augment_body, (col4row, row4col, sink, sink != -1)
        )
        return current + 1, u, v, col4row, row4col

    initial = (
        torch.zeros((), dtype=torch.long, device=device),
        torch.zeros(batch, n, dtype=dtype, device=device),
        torch.zeros(batch, m, dtype=dtype, device=device),
        torch.full((batch, n), -1, dtype=torch.long, device=device),
        torch.full((batch, m), -1, dtype=torch.long, device=device),
    )
    return while_loop(row_cond, row_body, initial)[3]


_warned = False


def _warn_experimental() -> None:
    global _warned  # noqa: PLW0603
    if (
        _warned
        or torch.compiler.is_compiling()
        or os.environ.get("TORCHMATCH_NO_EXPERIMENTAL_WARNING") == "1"
    ):
        return
    _warned = True
    warnings.warn(
        "torchmatch: the 'loop' mode of the PyTorch assignment solver runs on "
        "torch's while_loop, a prototype feature of PyTorch. "
        "Set TORCHMATCH_NO_EXPERIMENTAL_WARNING=1 to hide this warning.",
        UserWarning,
        stacklevel=4,  # the caller of jonker_batch
    )


def _prepare(work: torch.Tensor, *, check: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Replace ``+inf`` by each problem's sentinel; return ``(work, invalid)``.

    The sentinel of a problem is ``lo + (K + 1) * (hi - lo + 1)`` over its
    finite range ``[lo, hi]`` with 0. A problem with NaN, ``-inf``, or a
    sentinel that overflows is invalid: with ``check``, one host read raises
    on it; without, its costs are zeroed, so that its solve ends, and
    ``invalid`` marks it for a result of ``-1`` in every row.
    """
    finite = torch.isfinite(work)
    zero = work.new_zeros(())
    masked = torch.where(finite, work, zero)
    lo = torch.minimum(masked.amin(dim=(1, 2)), zero)
    hi = torch.maximum(masked.amax(dim=(1, 2)), zero)
    k = max(work.shape[-2], work.shape[-1])
    sentinel = lo + (k + 1) * (hi - lo + 1)
    has_nan = torch.isnan(work).any(dim=(1, 2))
    has_neg_inf = torch.isneginf(work).any(dim=(1, 2))
    overflow = torch.isinf(sentinel)
    if check:
        flags = torch.stack([has_nan.any(), has_neg_inf.any(), overflow.any()])
        any_nan, any_neg_inf, any_overflow = flags.tolist()
        if any_nan:
            msg = (
                "jonker: cost matrix contains NaN. Use +inf for forbidden pairs; "
                "NaN signals an upstream bug."
            )
            raise RuntimeError(msg)
        if any_neg_inf:
            msg = (
                "jonker: cost matrix contains -inf. Use +inf for forbidden pairs; "
                "-inf has no forbidden-edge meaning."
            )
            raise RuntimeError(msg)
        if any_overflow:
            msg = (
                "jonker: cost range too large for the +inf sentinel to stay finite "
                "in this dtype; rescale the costs or use float64."
            )
            raise RuntimeError(msg)
    invalid = has_nan | has_neg_inf | overflow
    work = torch.where(torch.isposinf(work), sentinel[:, None, None], work)
    return torch.where(invalid[:, None, None], zero, work), invalid


Mode = Literal["eager", "steps", "loop"]


def jonker_batch(
    costs: torch.Tensor, *, mode: Mode = "eager", check: bool = True
) -> torch.Tensor:
    """
    Solve a batch ``(B, N, M)`` of assignment problems on its device.

    ``mode`` is ``"eager"`` (plain PyTorch), ``"steps"`` (each search and
    augmentation step compiled, loops in Python), or ``"loop"`` (the whole
    solve compiled as one graph of nested ``while_loop`` operators, a
    prototype feature of PyTorch, which this mode warns about once).

    Returns ``(B, N)`` int64: the column of each row, or ``-1`` for a row
    left unmatched or matched along a forbidden (``+inf``) pair.
    Each problem has its own sentinel. With ``check``, NaN, ``-inf``, and a
    cost range too large for a finite sentinel raise after one host read;
    without, an invalid problem returns ``-1`` for every row.
    """
    if costs.dim() != 3:
        msg = f"costs must be 3D (B, N, M), got {costs.dim()}D"
        raise ValueError(msg)
    batch, n, m = costs.shape
    if batch == 0 or n == 0 or m == 0:
        return torch.full((batch, n), -1, dtype=torch.long, device=costs.device)
    work = costs if costs.dtype == torch.float64 else costs.to(torch.float32)
    work, invalid = _prepare(work, check=check)
    if n > m:
        col4row = _solve_wide(work.transpose(1, 2).contiguous(), mode)
        # Invert the transposed problem's assignment: column of each original row.
        result = torch.full((batch, n), -1, dtype=torch.long, device=costs.device)
        cols = torch.arange(m, device=costs.device).expand(batch, m)
        result.scatter_(1, col4row, cols)
    else:
        result = _solve_wide(work.contiguous(), mode)
    picked = torch.gather(costs, 2, result.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    forbidden = (result >= 0) & torch.isposinf(picked)
    return torch.where(forbidden | invalid[:, None], -1, result)


def jonker_single(
    cost: torch.Tensor, *, mode: Mode = "eager", check: bool = True
) -> torch.Tensor:
    """Solve one ``(N, M)`` problem; see :func:`jonker_batch`."""
    if cost.dim() != 2:
        msg = f"cost must be 2D (N, M), got {cost.dim()}D"
        raise ValueError(msg)
    return jonker_batch(cost.unsqueeze(0), mode=mode, check=check)[0]
