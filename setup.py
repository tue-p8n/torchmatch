"""Build the C++ extensions for torchmatch."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path

from setuptools import setup

# Allow building against PyTorch wheels with newer host GCC versions
os.environ.setdefault("TORCH_DONT_CHECK_COMPILER_ABI", "1")

IS_WINDOWS = sys.platform == "win32"

CSRC = Path("sources/torchmatch")
ASSIGNMENT_CPU_CSRC = CSRC / "assignment" / "cpu"
TRANSPORT_CSRC = CSRC / "transport"


def _read_module(name: str):
    """Read an import-free helper module from the package sources."""
    spec = importlib.util.spec_from_file_location(
        f"_torchmatch_{name}", CSRC / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABI = _read_module("_abi")
DIGEST = _read_module("_source_digest")


def _digest_define(stem: str) -> str:
    """Return the NAME=VALUE define stamping ``stem``'s shipped sources."""
    digest = DIGEST.source_digest(CSRC, stem)
    if digest is None:
        msg = f"no sources found for the {stem} extension under {CSRC}"
        raise RuntimeError(msg)
    return DIGEST.digest_define_kv(digest)


# By default no extensions are compiled -- the wheel ships C++ sources and
# compiles them at first import via torch.utils.cpp_extension.load (JIT).
# The JIT path detects the host CPU at runtime (e.g. AVX2/FMA) so users
# get locally-optimal code without a platform-specific wheel. The GPU
# solvers are Triton kernels compiled at first use, so no build step here
# involves CUDA.
#
# Set the BUILD_* variables to produce a wheel with precompiled extensions:
#   TORCHMATCH_BUILD_CPU=1        -- Jonker-Volgenant CPU kernel
#   TORCHMATCH_BUILD_TRANSPORT=1  -- network-simplex exact-EMD CPU kernel
#   TORCHMATCH_BUILD_STABLE_ABI=1 -- add Python's limited API (cp312-abi3 wheel)
BUILD_CPU = os.environ.get("TORCHMATCH_BUILD_CPU") == "1"
BUILD_TRANSPORT = os.environ.get("TORCHMATCH_BUILD_TRANSPORT") == "1"
BUILD_STABLE_ABI = os.environ.get("TORCHMATCH_BUILD_STABLE_ABI") == "1"
if os.environ.get("TORCHMATCH_BUILD_CUDA") == "1":
    msg = (
        "TORCHMATCH_BUILD_CUDA=1 is no longer supported: the GPU solvers are "
        "Triton kernels compiled at first use; unset TORCHMATCH_BUILD_CUDA."
    )
    raise ValueError(msg)


def _cxx_flags(
    *,
    precise_fp: bool = False,
    simd: bool = False,
    defines: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Return the host compiler flags (GCC or Clang, or MSVC on Windows)."""
    # Always target PyTorch's stable LibTorch ABI floor; add Python's limited
    # ABI when building a forward-compatible abi3 wheel.
    all_defines: list[str] = [ABI.TORCH_TARGET_DEFINE, *defines]
    if BUILD_STABLE_ABI:
        all_defines.append(ABI.PY_LIMITED_API_DEFINE)
    if IS_WINDOWS:
        # MSVC: precise floating point is the default; the AVX2 paths need
        # GCC or Clang, so the scalar paths are built.
        all_defines = ["NOMINMAX", "WIN32_LEAN_AND_MEAN", *all_defines]
        return [
            "/O2",
            "/std:c++20",
            "/Zc:__cplusplus",
            *(f"/D{d}" for d in all_defines),
        ]
    # -mavx2 / -mfma are x86-64-only; skip on aarch64 / other ISAs.
    x86 = simd and platform.machine() in ("x86_64", "AMD64")
    return [
        "-O3",
        "-std=c++20",
        *(["-fno-fast-math"] if precise_fp else []),
        *(["-mavx2", "-mfma"] if x86 else []),
        *(f"-D{d}" for d in all_defines),
    ]


def _ext_modules():
    if not BUILD_CPU and not BUILD_TRANSPORT:
        return []

    from torch.utils.cpp_extension import CppExtension  # noqa: PLC0415

    mods = []
    if BUILD_CPU:
        mods.append(
            CppExtension(
                name="torchmatch._assignment_cpu_impl",
                sources=[
                    str(ASSIGNMENT_CPU_CSRC / "jonker_dense_core.cpp"),
                    str(ASSIGNMENT_CPU_CSRC / "ops.cpp"),
                ],
                include_dirs=[str(ASSIGNMENT_CPU_CSRC)],
                extra_compile_args={
                    "cxx": _cxx_flags(
                        simd=True, defines=(_digest_define("_assignment_cpu_impl"),)
                    )
                },
                py_limited_api=BUILD_STABLE_ABI,
            )
        )

    if BUILD_TRANSPORT:
        mods.append(
            CppExtension(
                name="torchmatch._transport_cpu_impl",
                sources=[
                    str(TRANSPORT_CSRC / "matrix" / "cpu" / "ops.cpp"),
                    str(TRANSPORT_CSRC / "matrix" / "cpu" / "exact_emd_op.cpp"),
                    str(
                        TRANSPORT_CSRC
                        / "matrix"
                        / "cpu"
                        / "exact"
                        / "network_simplex.cpp"
                    ),
                ],
                include_dirs=[
                    str(TRANSPORT_CSRC / "matrix" / "cpu"),
                    str(TRANSPORT_CSRC / "matrix" / "cpu" / "exact"),
                ],
                # WHY -fno-fast-math: the network-simplex pivot selection
                # is numerically sensitive; -ffast-math can break the
                # tie-breaking comparisons and produce wrong pivots.
                extra_compile_args={
                    "cxx": _cxx_flags(
                        precise_fp=True,
                        defines=(_digest_define("_transport_cpu_impl"),),
                    )
                },
                py_limited_api=BUILD_STABLE_ABI,
            )
        )

    return mods


mods = _ext_modules()
if mods:
    from torch.utils.cpp_extension import BuildExtension

    class BuildOpLibraries(BuildExtension):
        """Build extensions that only register ops, with no Python module."""

        def get_export_symbols(self, ext):
            """
            Export only the extension's own symbols, without ``PyInit_``.

            The libraries register their ops from static initializers and
            load through torch.ops.load_library, so they define no
            ``PyInit_`` function; on Windows, exporting the one setuptools
            adds by default would fail to link.
            """
            return ext.export_symbols

    setup_kwargs: dict = {
        "ext_modules": mods,
        "cmdclass": {"build_ext": BuildOpLibraries},
    }
    if BUILD_STABLE_ABI:
        setup_kwargs["options"] = {
            "bdist_wheel": {"py_limited_api": ABI.PY_LIMITED_API_TAG}
        }
    setup(**setup_kwargs)
else:
    setup()
