"""
Registration of the GPU solvers in ``torch.ops.assignment``.

The JV ops ``jonker_dense`` and ``jonker_dense_batch`` keep the schema and
CPU kernel of the C++ extension and gain a CUDA kernel here. A CUDA call
runs the Triton solver of :mod:`torchmatch.assignment._triton.jonker`; without
Triton, it falls back to the PyTorch solver of
:mod:`torchmatch.assignment._torch`, with a one-time warning. A
``FunctionalTensorMode`` rule decomposes a CUDA call into the Triton kernel
itself, wrapped with :func:`torch.library.wrap_triton`, so that
``torch.compile`` and ``torch.export`` trace the kernel into their graph;
this is what :func:`torch.library.triton_op` does for an op it defines,
applied to ops whose schema the C++ extension owns.

``munkres``, ``lawler``, and ``hybrid`` are opaque CUDA custom ops backed
by persistent Triton kernels. They read flags back to the host between
steps, so the ops are tagged ``cudagraph_unsafe`` and raise inside CUDA
graph capture.

Nothing here imports Triton. The first CUDA solve imports Triton lazily.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import threading
import types
import warnings
from typing import Final

import torch

__all__ = [
    "TRITON_INSTALLED",
    "register",
    "run_persistent",
    "triton_jv",
    "warn_once",
]

#: Whether a Triton package is installed, looked up once at import without
#: importing it. A traced call routes on this; an eager call imports Triton.
TRITON_INSTALLED: Final[bool] = importlib.util.find_spec("triton") is not None

_lock = threading.Lock()
_jv_module: types.ModuleType | None = None
_jv_failed = False
_warned: set[str] = set()


def warn_once(key: str, message: str) -> None:
    """Issue ``message`` as a ``UserWarning`` the first time ``key`` is seen."""
    with _lock:
        if key in _warned:
            return
        _warned.add(key)
    warnings.warn(message, UserWarning, stacklevel=3)


def _disable_triton(exc: BaseException) -> None:
    global _jv_failed  # noqa: PLW0603
    with _lock:
        _jv_failed = True
    warn_once(
        "triton",
        "torchmatch: the Triton solvers are unavailable "
        f"({type(exc).__name__}: {exc}); "
        "CUDA solves fall back to the CPU or PyTorch solver.",
    )


def triton_jv() -> types.ModuleType | None:
    """
    Return the Triton JV module, or ``None`` when Triton cannot run.

    Imports Triton on the first call. A failed import, or a failed first
    launch reported through :func:`_disable_triton`, disables the module for
    the rest of the process and warns once.
    """
    global _jv_module  # noqa: PLW0603
    if _jv_failed:
        return None
    if _jv_module is not None:
        return _jv_module
    if not TRITON_INSTALLED:
        warn_once(
            "triton",
            "torchmatch: Triton is not installed; CUDA solves fall back "
            "to the CPU or PyTorch solver. Install the Triton that "
            "matches your PyTorch build to use the Triton solvers.",
        )
        return None
    try:
        module = importlib.import_module("torchmatch.assignment._triton.jonker")
    except Exception as exc:  # any import failure disables Triton
        _disable_triton(exc)
        return None
    with _lock:
        _jv_module = module
    return module


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _jonker_batch_cuda(costs: torch.Tensor) -> torch.Tensor:
    # A host read is impossible inside CUDA graph capture: there, an
    # invalid problem returns -1 in every row instead of raising.
    check = not _capturing()
    with torch.cuda.device(costs.device):
        jv = triton_jv()
        if jv is not None:
            try:
                out, flags = jv.launch(costs)
            except ValueError:
                raise
            except Exception as exc:  # a failed compile or launch
                _disable_triton(exc)
            else:
                if check and flags is not None:
                    jv.check_flags(flags)
                return out
        if not check:
            msg = (
                "jonker: Triton cannot run, and the PyTorch solver it falls "
                "back to synchronizes with the host, which CUDA graph capture "
                "forbids; install Triton or solve outside the captured region."
            )
            raise RuntimeError(msg)
        from torchmatch.assignment import _torch  # noqa: PLC0415

        return _torch.jonker_batch(costs)


def _jonker_dense_cuda(cost: torch.Tensor) -> torch.Tensor:
    if cost.dim() != 2:
        msg = f"cost must be 2D, got {cost.dim()}"
        raise RuntimeError(msg)
    return _jonker_batch_cuda(cost.unsqueeze(0))[0]


def _traced_batch(costs: torch.Tensor) -> torch.Tensor:
    jv = triton_jv()
    if jv is None:  # pragma: no cover  (checked by the caller)
        msg = "Triton is unavailable"
        raise RuntimeError(msg)
    out, _ = jv.launch(costs, traced=True)
    return out


def _traced_single(cost: torch.Tensor) -> torch.Tensor:
    return _traced_batch(cost.unsqueeze(0))[0]


def _decomposition(traced):
    """Return a ``FunctionalTensorMode`` rule that traces a CUDA call into Triton."""

    def rule(mode, op, types_, args, kwargs):
        from torch._subclasses.fake_tensor import FakeTensor  # noqa: PLC0415
        from torch._subclasses.functional_tensor import (  # noqa: PLC0415
            FunctionalTensor,
        )
        from torch.export._trace import (  # noqa: PLC0415
            custom_triton_ops_decomposition_disabled,
        )

        cost = args[0] if args else kwargs.get("cost", kwargs.get("costs"))
        unrecognized = [
            t
            for t in types_
            if not issubclass(t, FakeTensor)
            and t not in (torch.Tensor, FunctionalTensor)
        ]
        if (
            custom_triton_ops_decomposition_disabled()
            or unrecognized
            or not isinstance(cost, torch.Tensor)
            or cost.device.type != "cuda"
            or not TRITON_INSTALLED
            or triton_jv() is None
        ):
            # The opaque op: the C++ kernel on the CPU, the eager CUDA kernel
            # (which may fall back) on a GPU.
            return mode.__torch_dispatch__(op, types_, args, kwargs)
        with mode:
            return traced(*args, **kwargs)

    return rule


def _row_fake(cost: torch.Tensor) -> torch.Tensor:
    torch._check(cost.dim() == 2, lambda: "cost must be 2D")
    return cost.new_empty(cost.size(0), dtype=torch.long)


@functools.cache
def _import_persistent(name: str) -> types.ModuleType:
    return importlib.import_module(f"torchmatch.assignment._triton.{name}")


def _persistent_module(name: str) -> types.ModuleType | None:
    if triton_jv() is None:
        return None
    try:
        return _import_persistent(name)
    except Exception as exc:
        _disable_triton(exc)
        return None


def _is_solver_error(name: str, exc: BaseException) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    return str(exc).startswith((f"{name}:", f"{name} "))


def run_persistent(name: str, cost: torch.Tensor) -> torch.Tensor:
    """Run persistent Triton solver ``name`` on CUDA."""
    module = _persistent_module(name)
    if module is not None:
        try:
            return getattr(module, name)(cost)
        except ValueError:
            raise
        except Exception as exc:
            if _is_solver_error(name, exc):
                raise
            _disable_triton(exc)
    msg = (
        f"{name}: Triton cannot run; install the Triton that matches your "
        "PyTorch build, or use the JV solver (backend='jonker'), which "
        "falls back without Triton."
    )
    raise RuntimeError(msg)


def _define_persistent(name: str, summary: str) -> None:
    def impl(cost: torch.Tensor) -> torch.Tensor:
        if cost.device.type != "cuda":
            msg = f"{name}: cost must be a CUDA tensor, got {cost.device}"
            raise RuntimeError(msg)
        return run_persistent(name, cost)

    impl.__name__ = name
    impl.__doc__ = (
        f"{summary} (``torch.ops.assignment.{name}``).\n\n"
        "Solves one ``(N, M)`` problem on its CUDA device via a persistent\n"
        "Triton kernel and returns ``(N,)`` int64, the column of each row\n"
        "or ``-1``. Raises inside CUDA graph capture, since it reads flags\n"
        "back to the host between steps."
    )
    op = torch.library.custom_op(
        f"assignment::{name}",
        impl,
        mutates_args=(),
        tags=(torch.Tag.cudagraph_unsafe,),
    )
    op.register_fake(_row_fake)


_library: torch.library.Library | None = None


@functools.cache
def register() -> None:
    """Add the Triton CUDA kernels and ops to ``torch.ops.assignment``."""
    from torch._subclasses.functional_tensor import (  # noqa: PLC0415
        FunctionalTensorMode,
    )

    global _library  # noqa: PLW0603
    _library = torch.library.Library("assignment", "IMPL")
    _library.impl("jonker_dense", _jonker_dense_cuda, "CUDA")
    _library.impl("jonker_dense_batch", _jonker_batch_cuda, "CUDA")
    torch.library.register_torch_dispatch(
        "assignment::jonker_dense",
        FunctionalTensorMode,
        _decomposition(_traced_single),
        lib=_library,
    )
    torch.library.register_torch_dispatch(
        "assignment::jonker_dense_batch",
        FunctionalTensorMode,
        _decomposition(_traced_batch),
        lib=_library,
    )
    _define_persistent("munkres", "Classical Hungarian (Munkres) solver")
    _define_persistent("lawler", "Tree-augmentation (Lawler) Hungarian solver")
    _define_persistent("hybrid", "Adaptive (hybrid) Hungarian solver")
