"""
Unified dispatcher over the LAP solvers registered under ``torch.ops.assignment``.

``torchmatch.assignment.solve`` is the recommended entry point. It validates
the input, picks a solver, and returns a tensor whose rank is
``cost.ndim - 1`` (or a tuple if ``unpack=True``). Individual ops remain
exported at ``torchmatch.assignment.ops.<op_name>`` for callers who want
explicit control or are benchmarking.

The automatic choice (``Backend.AUTO``, and ``Backend.JONKER``, which routes
the same way) always runs a JV solver; it only decides where:

======================================  =====================================
cost                                    solver
======================================  =====================================
CPU tensor                              CPU JV (``jonker_dense``)
GPU, inside compile tracing or capture  Triton JV on the device, no host
                                        check; without Triton, the PyTorch
                                        solver under tracing, an error under
                                        capture
GPU, ``same_device=True``               Triton JV; without Triton, the
                                        PyTorch solver, with a warning
GPU, single problem                     Triton JV if wide (columns at least
                                        2 x rows) and at least 65536 cells,
                                        else CPU JV round trip
GPU, batch                              Triton JV if at least 64 problems of
                                        at least 1024 cells, or rectangular,
                                        else CPU JV round trip
GPU, no Triton                          CPU JV round trip
MPS                                     CPU JV round trip; with
                                        ``same_device=True`` or under tracing,
                                        the PyTorch solver
======================================  =====================================

Munkres, Lawler, Hybrid, and the PyTorch solver are never picked
automatically. The thresholds were measured for the Triton solver on an
RTX 3050 Laptop GPU with a Ryzen 9 5900HX, and can be overridden by
environment variables, read once at import: ``TORCHMATCH_TRITON_MIN_CELLS``
(65536), ``TORCHMATCH_TRITON_MIN_ASPECT`` (2), ``TORCHMATCH_TRITON_MIN_BATCH``
(64), and ``TORCHMATCH_TRITON_MIN_BATCH_CELLS`` (1024).
"""

from __future__ import annotations

import os
import types
import warnings
from enum import StrEnum
from typing import Final, Literal, overload

import torch

from torchmatch.assignment import _gpu, _torch
from torchmatch.assignment._validate import check_finite, skip_value_checks

__all__ = ["Backend", "resolve_backend", "route", "solve"]


class Backend(StrEnum):
    AUTO = "auto"
    JONKER = "jonker"
    MUNKRES = "munkres"
    LAWLER = "lawler"
    HYBRID = "hybrid"
    GREEDY = "greedy"
    TORCH = "torch"


# Indirection so tests can substitute recording stubs without poking
# torch.ops.assignment, which is harder to monkeypatch cleanly.
_OPS = types.SimpleNamespace(
    jonker_dense=torch.ops.assignment.jonker_dense,
    jonker_dense_batch=torch.ops.assignment.jonker_dense_batch,
    jonker_dense_batch_unpacked=torch.ops.assignment.jonker_dense_batch_unpacked,
    munkres=torch.ops.assignment.munkres,
    lawler=torch.ops.assignment.lawler,
    hybrid=torch.ops.assignment.hybrid,
    greedy=torch.ops.assignment.greedy,
    torch_batch=_torch.jonker_batch,
)


def _coerce_backend(value: Backend | str) -> Backend:
    try:
        return Backend(value)
    except ValueError as err:
        msg = (
            f"torchmatch.assignment.solve: unknown backend {value!r}; "
            f"valid values are {[b.value for b in Backend]}"
        )
        raise ValueError(msg) from err


def _env_number(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        warnings.warn(
            f"torchmatch: ignoring {name}={raw!r}, which is not a number; "
            f"using {default:g}",
            UserWarning,
            stacklevel=2,
        )
        return default


#: Routing thresholds of a GPU cost (see the module docstring), read once at
#: import so that a traced call does not read the environment.
TRITON_MIN_CELLS: Final = _env_number("TORCHMATCH_TRITON_MIN_CELLS", 65536)
TRITON_MIN_ASPECT: Final = _env_number("TORCHMATCH_TRITON_MIN_ASPECT", 2)
TRITON_MIN_BATCH: Final = _env_number("TORCHMATCH_TRITON_MIN_BATCH", 64)
TRITON_MIN_BATCH_CELLS: Final = _env_number("TORCHMATCH_TRITON_MIN_BATCH_CELLS", 1024)

Route = Literal["cpu", "triton", "round_trip", "torch", "capture_error"]


def route(  # noqa: PLR0911, PLR0913
    device_type: str,
    shape: tuple[int, ...],
    *,
    same_device: bool,
    tracing: bool,
    capturing: bool,
    triton: bool,
) -> Route:
    """
    Pick where the JV solve of ``shape`` runs; a pure function of its inputs.

    Returns ``"cpu"`` (the CPU solver, for a CPU cost), ``"triton"`` (the
    Triton solver on the cost's device), ``"round_trip"`` (the CPU solver on
    a copy, with the result moved back), ``"torch"`` (the PyTorch solver on
    the cost's device), or ``"capture_error"`` (nothing can run: CUDA graph
    capture without Triton). An MPS cost takes the round trip unless
    ``same_device`` or tracing asks for the device, where it runs the PyTorch
    solver.
    """
    if device_type == "cpu":
        return "cpu"
    if device_type == "mps":
        if tracing or same_device:
            return "torch"
        return "round_trip"
    if tracing or capturing:
        if triton:
            return "triton"
        return "capture_error" if capturing else "torch"
    if same_device:
        return "triton" if triton else "torch"
    if not triton:
        return "round_trip"
    if len(shape) == 2:
        n, m = shape
        wide = m >= TRITON_MIN_ASPECT * n
        return "triton" if wide and n * m >= TRITON_MIN_CELLS else "round_trip"
    b, n, m = shape
    many = b >= TRITON_MIN_BATCH and n * m >= TRITON_MIN_BATCH_CELLS
    return "triton" if many or n != m else "round_trip"


def _context(cost: torch.Tensor) -> tuple[bool, bool]:
    """Return ``(tracing, capturing)`` for ``cost``; reads no tensor value."""
    tracing = skip_value_checks(cost)
    capturing = (
        not tracing and cost.is_cuda and torch.cuda.is_current_stream_capturing()
    )
    return tracing, capturing


def _jv_route(cost: torch.Tensor, *, same_device: bool) -> Route:
    tracing, capturing = _context(cost)
    if cost.device.type in ("cpu", "mps"):
        triton = False
    elif tracing:
        # A traced call routes on the installed package; the registered op
        # decides at trace time whether the Triton kernel can be traced.
        triton = _gpu.TRITON_INSTALLED
    else:
        triton = _gpu.triton_jv() is not None
    return route(
        cost.device.type,
        tuple(cost.shape),
        same_device=same_device,
        tracing=tracing,
        capturing=capturing,
        triton=triton,
    )


_ALLOW_NATIVE_UNPACK = True


def _unpack_packed_3d(
    packed: torch.Tensor, m: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorised compaction of a packed ``(B, N)`` row→col tensor.

    Returns (matches, unmatched_rows, unmatched_cols, n_matched) with the
    same shape contract as ``jonker_dense_batch_unpacked``: matched entries
    sit at ``[0, n_matched[b])`` in each output, padding past that is
    unspecified.
    """
    b, n = packed.shape
    device = packed.device

    matched_mask = packed >= 0
    n_matched = matched_mask.sum(dim=-1)

    # Stable argsort on ~matched_mask: False (matched) sorts ahead of
    # True (unmatched), so matched rows compact to the front.
    match_order = torch.argsort((~matched_mask).long(), dim=-1, stable=True)
    row_idx = torch.arange(n, device=device).expand(b, n)
    sorted_rows = torch.gather(row_idx, 1, match_order)
    sorted_cols = torch.gather(packed, 1, match_order)
    matches = torch.stack([sorted_rows, sorted_cols], dim=-1)  # (B, N, 2)

    # Unmatched rows: argsort matched_mask itself; False (unmatched)
    # sorts ahead. Compaction front-loads the unmatched row indices.
    unmatched_order = torch.argsort(matched_mask.long(), dim=-1, stable=True)
    unmatched_rows = torch.gather(row_idx, 1, unmatched_order)

    # Unmatched cols: mark matched col indices in a (B, m) bool, invert,
    # then apply the same front-loading compaction. Unmatched rows scatter
    # into a spare trailing column so they never clear a real column's mark.
    col_mask = torch.zeros(b, m + 1, dtype=torch.bool, device=device)
    col_idx_for_scatter = torch.where(matched_mask, packed, m)
    col_mask.scatter_(1, col_idx_for_scatter, True)
    unmatched_col_mask = ~col_mask[:, :m]
    col_order = torch.argsort((~unmatched_col_mask).long(), dim=-1, stable=True)
    col_range = torch.arange(m, device=device).expand(b, m)
    unmatched_cols = torch.gather(col_range, 1, col_order)

    return matches, unmatched_rows, unmatched_cols, n_matched


def _unpack_packed(packed: torch.Tensor, m: int) -> tuple[torch.Tensor, ...]:
    """Derive the unpacked tuple from a packed row→col tensor."""
    if packed.ndim == 1:
        if packed.is_cuda and torch.cuda.is_current_stream_capturing():
            msg = (
                "torchmatch.assignment.solve: unpack=True on a single problem "
                "returns tensors whose sizes depend on the result, which CUDA "
                "graph capture cannot record; unpack a batch instead"
            )
            raise RuntimeError(msg)
        matches3, ur3, uc3, n_matched = _unpack_packed_3d(packed.unsqueeze(0), m)
        k = int(n_matched.item())
        n = packed.size(0)
        return matches3[0, :k], ur3[0, : n - k], uc3[0, : m - k]
    return _unpack_packed_3d(packed, m)


def _finish(
    packed: torch.Tensor, m: int, *, unpack: bool
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    return _unpack_packed(packed, m) if unpack else packed


def _solve_cpu(
    cost: torch.Tensor, *, unpack: bool
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    if cost.ndim == 2:
        return _finish(_OPS.jonker_dense(cost), cost.size(1), unpack=unpack)
    if unpack and _ALLOW_NATIVE_UNPACK:
        return _OPS.jonker_dense_batch_unpacked(cost)
    return _finish(_OPS.jonker_dense_batch(cost), cost.size(2), unpack=unpack)


def _solve_torch(cost: torch.Tensor) -> torch.Tensor:
    tracing, capturing = _context(cost)
    if capturing:
        msg = (
            "torchmatch.assignment.solve: the PyTorch solver synchronizes with "
            "the host, which CUDA graph capture forbids; use the Triton JV "
            "solver (backend='jonker') or solve outside the captured region"
        )
        raise RuntimeError(msg)
    # Only the while_loop form traces into one graph; it skips the host check.
    mode = "loop" if tracing else "eager"
    batch = cost if cost.ndim == 3 else cost.unsqueeze(0)
    packed = _OPS.torch_batch(batch, mode=mode, check=not tracing)
    return packed if cost.ndim == 3 else packed[0]


def _solve_jv(
    cost: torch.Tensor, where: Route, *, unpack: bool
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    m = cost.size(-1)
    if where == "cpu":
        return _solve_cpu(cost, unpack=unpack)
    if where == "triton":
        op = _OPS.jonker_dense if cost.ndim == 2 else _OPS.jonker_dense_batch
        return _finish(op(cost), m, unpack=unpack)
    if where == "round_trip":
        result = _solve_cpu(cost.cpu(), unpack=unpack)
        if isinstance(result, tuple):
            return tuple(t.to(cost.device) for t in result)
        return result.to(cost.device)
    if where == "torch":
        if cost.device.type == "mps" and not skip_value_checks(cost):
            _gpu.warn_once(
                "torch-fallback-mps",
                "torchmatch: same_device=True on MPS runs on the slower "
                "PyTorch solver.",
            )
        elif not skip_value_checks(cost):
            _gpu.warn_once(
                "torch-fallback",
                "torchmatch: Triton cannot run; this GPU solve runs on the "
                "slower PyTorch solver.",
            )
        return _finish(_solve_torch(cost), m, unpack=unpack)
    msg = (
        "torchmatch.assignment.solve: Triton cannot run, and no other GPU "
        "solver can run inside CUDA graph capture; install Triton or solve "
        "outside the captured region"
    )
    raise RuntimeError(msg)


def _solve_primed(cost: torch.Tensor, op_name: str) -> torch.Tensor:
    if cost.device.type != "cuda":
        msg = f"torchmatch.assignment.solve: {op_name} needs a CUDA tensor"
        raise ValueError(msg)
    op = getattr(_OPS, op_name)
    if cost.ndim == 2:
        return op(cost)
    if cost.size(0) == 0:
        return cost.new_empty(0, cost.size(1), dtype=torch.long)
    return torch.stack([op(cost[b]) for b in range(cost.size(0))], dim=0)


def _validate(cost: torch.Tensor) -> None:
    if cost.ndim not in (2, 3):
        msg = f"torchmatch.assignment.solve: cost.ndim must be 2 or 3, got {cost.ndim}"
        raise ValueError(msg)
    if cost.dtype not in (torch.float32, torch.float64):
        msg = (
            "torchmatch.assignment.solve: cost.dtype must be float32 or float64, "
            f"got {cost.dtype}"
        )
        raise ValueError(msg)
    if cost.device.type not in ("cpu", "cuda", "mps"):
        msg = (
            "torchmatch.assignment.solve: cost.device must be cpu, cuda, or mps, "
            f"got {cost.device}"
        )
        raise ValueError(msg)


def _check_values(cost: torch.Tensor) -> None:
    # RuntimeError (not ValueError) mirrors what the C++ ops raise via
    # TORCH_CHECK on the same invariants, so a caller catching by type sees
    # one consistent surface. check_finite stands aside under tracing (see
    # its docstring), and this check also stands aside inside CUDA graph
    # capture, where a host read is illegal.
    if _context(cost)[1]:
        return
    bad = check_finite(cost)
    if bad is not None:
        msg = f"torchmatch.assignment.solve: cost contains {bad}"
        raise RuntimeError(msg)


@overload
def solve(
    cost: torch.Tensor,
    *,
    backend: Backend | str = ...,
    unpack: Literal[False] = False,
    same_device: bool = ...,
) -> torch.Tensor: ...


@overload
def solve(
    cost: torch.Tensor,
    *,
    backend: Backend | str = ...,
    unpack: Literal[True],
    same_device: bool = ...,
) -> tuple[torch.Tensor, ...]: ...


def solve(
    cost: torch.Tensor,
    *,
    backend: Backend | str = Backend.AUTO,
    unpack: bool = False,
    same_device: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """
    Solve the linear assignment problem of ``cost``.

    Parameters
    ----------
    cost
        Cost matrix ``(N, M)`` or batch ``(B, N, M)``, float32 or float64, on
        the CPU, a CUDA device, or an MPS device (float32; MPS has no
        float64). ``+inf`` marks a forbidden pair; NaN and
        ``-inf`` raise ``RuntimeError``.
    backend
        Solver choice (see :class:`Backend`). ``"auto"`` and ``"jonker"``
        run a JV solver and pick where it runs; ``"munkres"``, ``"lawler"``,
        and ``"hybrid"`` run the persistent Triton solvers on CUDA;
        ``"greedy"`` runs the greedy heuristic; ``"torch"`` runs the PyTorch
        JV solver on the cost's device.
    unpack
        Return ``(matches, unmatched_rows, unmatched_cols)`` (single problem)
        or ``(matches, unmatched_rows, unmatched_cols, n_matched)`` (batch)
        instead of the row-to-column tensor.
    same_device
        For a GPU cost, solve on the device even where a CPU round trip
        would be faster; without Triton, this runs the PyTorch solver. For an
        MPS cost, this runs the PyTorch solver.

    Returns
    -------
    matches
        int64 column of each row, ``-1`` where a row stays unmatched; shape
        ``(N,)`` or ``(B, N)``, on the cost's device.

    """
    backend = _coerce_backend(backend)
    _validate(cost)
    if backend in (Backend.AUTO, Backend.JONKER):
        where = _jv_route(cost, same_device=same_device)
        if where != "triton":
            # The Triton solver flags invalid costs itself, after one read.
            _check_values(cost)
        return _solve_jv(cost, where, unpack=unpack)
    m = cost.size(-1)
    _check_values(cost)
    if backend in (Backend.MUNKRES, Backend.LAWLER, Backend.HYBRID):
        return _finish(_solve_primed(cost, backend.value), m, unpack=unpack)
    if backend == Backend.GREEDY:
        return _finish(_OPS.greedy(cost), m, unpack=unpack)
    if backend == Backend.TORCH:
        return _finish(_solve_torch(cost), m, unpack=unpack)
    msg = f"torchmatch.assignment.solve: backend {backend!r} not dispatched"
    raise RuntimeError(msg)  # unreachable; enum is exhaustive


def resolve_backend(
    cost: torch.Tensor,
    *,
    backend: Backend | str = Backend.AUTO,
    same_device: bool = False,
) -> str:
    """
    Return the solver that ``solve()`` would dispatch to.

    Useful for debugging the automatic routing and for asserting which
    solver fires in a test or benchmark.

    Parameters
    ----------
    cost
        Cost matrix (N, M) or (B, N, M) on the target device.
    backend
        Backend hint. Values other than ``"auto"`` and ``"jonker"`` are
        echoed back as their string value (e.g. ``"munkres"``).
    same_device
        As in :func:`solve`.

    Returns
    -------
    name
        A ``torch.ops.assignment`` op name for a solve on the cost's device
        (``"jonker_dense"`` or ``"jonker_dense_batch"``), the same prefixed
        with ``"cpu:"`` for a CPU round trip (``"cpu:jonker_dense"``), or
        ``"torch"`` for the PyTorch solver.

    """
    backend = _coerce_backend(backend)
    if backend not in (Backend.AUTO, Backend.JONKER):
        return backend.value
    where = _jv_route(cost, same_device=same_device)
    cpu_op = "jonker_dense" if cost.ndim == 2 else "jonker_dense_batch"
    if where == "cpu":
        return cpu_op
    if where == "round_trip":
        return f"cpu:{cpu_op}"
    if where == "triton":
        return "jonker_dense" if cost.ndim == 2 else "jonker_dense_batch"
    if where == "torch":
        return where
    msg = (
        "torchmatch.assignment.resolve_backend: no GPU solver can run inside "
        "CUDA graph capture without Triton"
    )
    raise RuntimeError(msg)
