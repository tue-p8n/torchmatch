"""Loader for the transport CPU extension."""

from __future__ import annotations

import functools
import os
import warnings
from typing import Final

import torch

from torchmatch._abi import TORCH_TARGET_DEFINE
from torchmatch._native import add_torch_dll_directory, binary_matches_sources, jit_load
from torchmatch.transport._loader import PACKAGE_DIR, find_prebuilt, force_jit

__all__ = ["load_cpu"]

_STEM: Final[str] = "_transport_cpu_impl"
_EXT_NAME: Final[str] = "torchmatch_transport_cpu"
_CSRC_DIR: Final = PACKAGE_DIR / "transport" / "matrix" / "cpu"


def _jit_build() -> None:
    # WHY precise floating point (-fno-fast-math, MSVC's default): the
    # network-simplex pivot selection is numerically sensitive; fast math
    # can break tie-breaking comparisons and produce wrong pivots.
    jit_load(
        _STEM,
        name=_EXT_NAME,
        sources=[
            str(_CSRC_DIR / "ops.cpp"),
            str(_CSRC_DIR / "exact_emd_op.cpp"),
            str(_CSRC_DIR / "exact" / "network_simplex.cpp"),
        ],
        extra_include_paths=[str(_CSRC_DIR), str(_CSRC_DIR / "exact")],
        precise_fp=True,
        defines=(TORCH_TARGET_DEFINE,),
    )


def _register_python_ops() -> None:
    # The Sinkhorn-family custom_ops live entirely in Python; importing
    # the modules triggers the @torch.library.custom_op decorators.
    from torchmatch.transport.matrix import (  # noqa: F401, PLC0415
        _log_sinkhorn,
        _sinkhorn_divergence,
        _unbalanced_sinkhorn,
    )


def _register_exact_emd_fake() -> None:
    from torchmatch.transport.matrix._exact_emd import _register_fake  # noqa: PLC0415

    _register_fake()


@functools.cache
def load_cpu() -> None:
    """
    Register ``torch.ops.transport.*`` (CPU backend).

    Always registers the Python-side Sinkhorn custom_ops; additionally
    loads the C++ ``exact_emd`` extension when a prebuilt ``.so`` is
    shipped in the wheel or a C++ toolchain is available for the JIT
    fallback. With ``TORCHMATCH_SKIP_TRANSPORT=1`` at build time and no
    toolchain at install, the extension is absent and EXACT_EMD fails
    with a targeted RuntimeError at call time; the Sinkhorn backends
    keep working. Set ``TORCHMATCH_DEBUG_LOADER=1`` to surface the
    underlying JIT failure when diagnosing a partially-broken extension.
    """
    _register_python_ops()

    if (
        not force_jit()
        and (path := find_prebuilt(_STEM)) is not None
        and binary_matches_sources(_STEM, path)
    ):
        add_torch_dll_directory()
        torch.ops.load_library(str(path))
        _register_exact_emd_fake()
        return
    try:
        _jit_build()
    except Exception as exc:
        # No prebuilt, no toolchain (or sources stripped from the wheel
        # with TORCHMATCH_SKIP_TRANSPORT). Leave EXACT_EMD inert; the
        # Python wrapper detects the missing op and raises a clean error.
        # The opt-in warning lets users diagnose partially-broken loads
        # (compiler ran but library registration failed mid-way).
        if os.environ.get("TORCHMATCH_DEBUG_LOADER") == "1":
            warnings.warn(
                f"torchmatch.transport CPU extension JIT load failed: {exc!r}. "
                "EXACT_EMD will be unavailable; Sinkhorn backends still work.",
                stacklevel=2,
            )
        return
    _register_exact_emd_fake()
