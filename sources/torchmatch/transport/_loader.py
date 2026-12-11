"""
Shared load helpers for the torchmatch-transport extension.

``PACKAGE_DIR`` points one level up from the transport sub-package, so that
``find_prebuilt()`` locates ``_transport_cpu_impl*`` (``.so``, or ``.pyd`` on
Windows) in the ``torchmatch/`` package root, which is where the extension is installed.
"""

from __future__ import annotations

import functools
import os
import pathlib
import typing
from collections.abc import Callable, Iterable

import torch

from torchmatch._native import (
    PACKAGE_DIR,
    find_library,
    load_prebuilt_or_jit,
)

__all__ = [
    "PACKAGE_DIR",
    "ensure_transport_namespace",
    "find_prebuilt",
    "force_jit",
    "load_extension_module",
    "register_batch_plan_fakes",
    "register_divergence_fakes",
]

# Points to site-packages/torchmatch/ (one level up from torchmatch/transport/).
_SUBPKG_ROOT = PACKAGE_DIR


def force_jit() -> bool:
    return os.environ.get("TORCHMATCH_FORCE_JIT") == "1"


def find_prebuilt(stem: str) -> pathlib.Path | None:
    """Locate a prebuilt ``{stem}*`` library inside the torchmatch package, if any."""
    return find_library(_SUBPKG_ROOT, stem)


def load_extension_module(
    stem: str,
    jit_build: Callable[[], typing.Any],
    register_fakes: Callable[[], None],
) -> None:
    """Run the prebuilt-or-JIT decision, then register FakeTensor kernels."""
    load_prebuilt_or_jit(
        stem,
        find_prebuilt_fn=find_prebuilt,
        force_jit_fn=force_jit,
        jit_build=jit_build,
        register_fakes=register_fakes,
    )


@functools.cache
def _transport_library() -> torch.library.Library:
    return torch.library.Library("transport", "FRAGMENT")


def ensure_transport_namespace() -> None:
    """
    Register an empty torch.ops.transport fragment from Python.

    Lets the transport sub-package publish its namespace without forcing a
    C++ toolchain. Idempotent; safe to call from both the CPU and CUDA loaders.
    """
    _transport_library()


def _register(
    op_names: Iterable[str],
    fake: Callable[..., typing.Any],
    *,
    namespace: str = "transport",
) -> None:
    for name in op_names:
        torch.library.register_fake(f"{namespace}::{name}")(fake)


def register_batch_plan_fakes(
    op_names: Iterable[str], *, namespace: str = "transport"
) -> None:
    """(costs: (B, N, M)) -> (B, N, M) transport plan, same dtype as costs."""

    def _fake(costs: torch.Tensor) -> torch.Tensor:
        torch._check(costs.dim() == 3, lambda: "costs must be 3D (B, N, M)")
        return costs.new_empty(costs.size(0), costs.size(1), costs.size(2))

    _register(op_names, _fake, namespace=namespace)


def register_divergence_fakes(
    op_names: Iterable[str], *, namespace: str = "transport"
) -> None:
    """(costs: (B, N, M)) -> (B,) scalar divergence per batch."""

    def _fake(costs: torch.Tensor) -> torch.Tensor:
        torch._check(costs.dim() == 3, lambda: "costs must be 3D (B, N, M)")
        return costs.new_empty(costs.size(0))

    _register(op_names, _fake, namespace=namespace)
