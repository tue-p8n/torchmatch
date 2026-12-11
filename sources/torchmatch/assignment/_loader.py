"""
Shared load helpers for the torchmatch-assignment extension.

``PACKAGE_DIR`` points one level up from the assignment sub-package, so that
``find_prebuilt()`` locates ``_assignment_cpu_impl*`` (``.so``, or ``.pyd`` on
Windows) in the ``torchmatch/`` package root, which is where the extension is installed.
"""

from __future__ import annotations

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
    "find_prebuilt",
    "force_jit",
    "load_extension_module",
    "register_batch_row_fakes",
    "register_batch_unpacked_fakes",
    "register_row_fakes",
]

# Points to site-packages/torchmatch/ (one level up from torchmatch/assignment/).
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


def _register(
    op_names: Iterable[str],
    fake: Callable[..., typing.Any],
    *,
    namespace: str = "assignment",
) -> None:
    for name in op_names:
        torch.library.register_fake(f"{namespace}::{name}")(fake)


def register_row_fakes(
    op_names: Iterable[str], *, namespace: str = "assignment"
) -> None:
    """(cost: 2D) -> (N,) int64 row->col mapping."""

    def _fake(cost: torch.Tensor) -> torch.Tensor:
        torch._check(cost.dim() == 2, lambda: "cost must be 2D")
        return cost.new_empty(cost.size(0), dtype=torch.long)

    _register(op_names, _fake, namespace=namespace)


def register_batch_row_fakes(
    op_names: Iterable[str], *, namespace: str = "assignment"
) -> None:
    """(costs: (B, N, M)) -> (B, N) int64 per-problem row->col mapping."""

    def _fake(costs: torch.Tensor) -> torch.Tensor:
        torch._check(costs.dim() == 3, lambda: "costs must be 3D (B, N, M)")
        return costs.new_empty(costs.size(0), costs.size(1), dtype=torch.long)

    _register(op_names, _fake, namespace=namespace)


def register_batch_unpacked_fakes(
    op_names: Iterable[str], *, namespace: str = "assignment"
) -> None:
    """(costs: (B, N, M)) -> (matches, ur, uc, n_matched) tuple."""

    def _fake(
        costs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        torch._check(costs.dim() == 3, lambda: "costs must be 3D (B, N, M)")
        b, n, m = costs.size(0), costs.size(1), costs.size(2)
        return (
            costs.new_empty(b, n, 2, dtype=torch.long),
            costs.new_empty(b, n, dtype=torch.long),
            costs.new_empty(b, m, dtype=torch.long),
            costs.new_empty(b, dtype=torch.long),
        )

    _register(op_names, _fake, namespace=namespace)
