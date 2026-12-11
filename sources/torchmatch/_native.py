"""
Platform details and shared native-extension loading for torchmatch.

The extensions build with GCC or Clang on Linux and macOS and with MSVC on
Windows, through :func:`torch.utils.cpp_extension.load`. Every binary is
stamped with a SHA-256 digest of its C++ sources (``_source_digest``), and
prebuilt binaries whose embedded digest disagrees with the installed sources
are skipped in favor of a content-addressed JIT build.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import pathlib
import platform
import shutil
import sys
import sysconfig
import typing
from collections.abc import Callable, Iterable, Iterator

from torchmatch._source_digest import (
    digest_define_kv,
    read_embedded_digest,
    source_digest,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "IS_WINDOWS",
    "LIBRARY_SUFFIXES",
    "PACKAGE_DIR",
    "add_torch_dll_directory",
    "binary_matches_sources",
    "cxx_flags",
    "find_library",
    "jit_build_root",
    "jit_load",
    "load_prebuilt_or_jit",
]

IS_WINDOWS: typing.Final[bool] = sys.platform == "win32"

#: Suffixes of a loadable extension library: ``.so`` on Linux and macOS,
#: ``.pyd`` (or ``.dll``) on Windows.
LIBRARY_SUFFIXES: typing.Final[tuple[str, ...]] = (".so", ".pyd", ".dll")

#: Package root (``site-packages/torchmatch/``) where prebuilt libraries live.
PACKAGE_DIR: typing.Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent

# Keep <windows.h>, should any header include it, from defining the min and
# max macros, which break std::min and std::max.
_WINDOWS_DEFINES: typing.Final[tuple[str, ...]] = ("NOMINMAX", "WIN32_LEAN_AND_MEAN")

# Bump to invalidate every existing JIT build directory for a change in how
# the build is driven that the key below would not otherwise capture.
_BUILD_KEY_SALT: typing.Final[str] = "torchmatch-jit-1"


def cxx_flags(
    *,
    avx2: bool = False,
    precise_fp: bool = False,
    defines: Iterable[str] = (),
) -> list[str]:
    """
    Return the host compiler flags of a C++ extension.

    ``avx2`` enables AVX2 and FMA code generation (GCC and Clang only; the
    MSVC build keeps the scalar paths). ``precise_fp`` forbids value-changing
    floating-point optimizations, which MSVC already forbids by default.
    ``defines`` are preprocessor definitions, ``NAME`` or ``NAME=VALUE``.
    """
    if IS_WINDOWS:
        return [
            "/O2",
            "/std:c++20",
            "/Zc:__cplusplus",
            *(f"/D{name}" for name in (*_WINDOWS_DEFINES, *defines)),
        ]
    return [
        "-O3",
        "-std=c++20",
        *(["-mavx2", "-mfma"] if avx2 else []),
        *(["-fno-fast-math"] if precise_fp else []),
        *(f"-D{name}" for name in defines),
    ]


def find_library(directory: pathlib.Path, stem: str) -> pathlib.Path | None:
    """Return the first library ``{stem}*`` in ``directory`` with a library suffix."""
    for path in sorted(directory.glob(f"{stem}*")):
        if path.suffix in LIBRARY_SUFFIXES:
            return path
    return None


@functools.cache
def add_torch_dll_directory() -> None:
    """
    Put PyTorch's library folder on the DLL search path (Windows only).

    A prebuilt Windows library links against the DLLs of PyTorch
    (``torch_cpu.dll``). ``import torch`` already registers that folder;
    registering it again here keeps the library loadable however PyTorch
    was initialized. Elsewhere this does nothing.
    """
    if not IS_WINDOWS:
        return
    import torch  # noqa: PLC0415

    lib = pathlib.Path(torch.__file__).resolve().parent / "lib"
    if lib.is_dir():
        # The handle is kept for the life of the process: closing it would
        # remove the folder from the search path again.
        _dll_handles.append(os.add_dll_directory(str(lib)))  # type: ignore[attr-defined]


_dll_handles: list[object] = []


def binary_matches_sources(
    stem: str,
    path: pathlib.Path,
    package_dir: pathlib.Path = PACKAGE_DIR,
) -> bool:
    """
    Return whether a prebuilt binary matches the installed C++ sources.

    Checked before ``torch.ops.load_library`` because loading registers ops
    irreversibly. With no sources to compare against (an unknown stem or a
    binary-only install), the binary is accepted as-is.
    """
    expected = source_digest(package_dir, stem)
    if expected is None:
        return True
    embedded = read_embedded_digest(path)
    if embedded == expected:
        return True
    found = "no source digest" if embedded is None else f"source digest {embedded[:19]}"
    print(  # noqa: T201
        f"Warning: skipping {path.name} ({found}, expected {expected[:19]}); "
        "falling back to JIT compilation.",
        file=sys.stderr,
    )
    return False


def jit_build_root() -> pathlib.Path:
    """Return torchmatch's content-addressed JIT build cache directory."""
    from torch.utils.cpp_extension import get_default_build_root  # noqa: PLC0415

    root = os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
    return pathlib.Path(root) / "torchmatch"


def _compiler_identity(command: str) -> str:
    """Resolve each token of a compiler command to a real path."""
    resolved = []
    for word in command.split():
        found = shutil.which(word)
        resolved.append(os.path.realpath(found) if found else word)
    return " ".join(resolved)


def _build_key(
    *,
    digest: str,
    extra_cflags: Iterable[str],
) -> str:
    """Return a SHA-256 key over every input that shapes a JIT-built binary."""
    import torch  # noqa: PLC0415

    inputs: dict[str, typing.Any] = {
        "salt": _BUILD_KEY_SALT,
        "digest": digest,
        "extra_cflags": list(extra_cflags),
        "torch": torch.__version__,
        "torch_dir": str(pathlib.Path(torch.__file__).resolve().parent),
        "python_include": sysconfig.get_paths()["include"],
        "machine": platform.machine(),
        "cxx": _compiler_identity(os.environ.get("CXX", "c++")),
    }
    payload = json.dumps(inputs, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


@contextlib.contextmanager
def _exclusive_lock(path: pathlib.Path) -> Iterator[None]:
    """Hold an exclusive ``flock`` on ``path`` for the duration of the block."""
    if fcntl is None:  # pragma: no cover - non-POSIX hosts
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(  # noqa: T201
                f"torchmatch: waiting for another process building in {path.parent} "
                f"(lock {path.name}).",
                file=sys.stderr,
            )
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def jit_load(  # noqa: PLR0913
    stem: str,
    *,
    name: str,
    sources: Iterable[str | pathlib.Path],
    extra_include_paths: Iterable[str | pathlib.Path],
    avx2: bool = False,
    precise_fp: bool = False,
    defines: Iterable[str] = (),
    package_dir: pathlib.Path = PACKAGE_DIR,
    source_dirs: tuple[str, ...] | None = None,
) -> pathlib.Path:
    """
    Build an extension from source into a content-addressed directory and load it.

    The directory is ``jit_build_root() / f"{name}_{key[:16]}"``, keyed on
    the source digest, compiler flags, torch version/install path, Python
    headers, architecture, and compiler binary. Runs under an exclusive
    ``flock`` and verifies the embedded source digest after building.
    """
    from torch.utils import cpp_extension  # noqa: PLC0415

    digest = source_digest(package_dir, stem, source_dirs=source_dirs)
    if digest is None:
        msg = f"no sources for the {stem!r} extension under {package_dir}"
        raise RuntimeError(msg)

    src_list = [str(src) for src in sources]
    base_defines = tuple(defines)
    base_cflags = cxx_flags(avx2=avx2, precise_fp=precise_fp, defines=base_defines)
    stamped_cflags = cxx_flags(
        avx2=avx2,
        precise_fp=precise_fp,
        defines=(*base_defines, digest_define_kv(digest)),
    )
    key = _build_key(digest=digest, extra_cflags=base_cflags)
    build_name = f"{name}_{key[:16]}"
    root = jit_build_root()
    build_dir = root / build_name

    with _exclusive_lock(root / f"{build_name}.lock"):
        build_dir.mkdir(parents=True, exist_ok=True)
        # Remove any stale PyTorch lock left behind by a crashed builder.
        (build_dir / "lock").unlink(missing_ok=True)
        existing = find_library(build_dir, build_name)
        if existing is not None and read_embedded_digest(existing) != digest:
            shutil.rmtree(build_dir)
            build_dir.mkdir(parents=True, exist_ok=True)
        cpp_extension.load(
            name=build_name,
            sources=src_list,
            extra_cflags=stamped_cflags,
            extra_include_paths=[str(path) for path in extra_include_paths],
            build_directory=str(build_dir),
            is_python_module=False,
            verbose=False,
        )
        binary = find_library(build_dir, build_name) or (build_dir / f"{build_name}.so")
        embedded = read_embedded_digest(binary)
    if embedded != digest:
        msg = (
            f"{binary} carries source digest {embedded!r}, expected {digest!r}; "
            f"delete {build_dir} and load again"
        )
        raise RuntimeError(msg)
    return binary


def load_prebuilt_or_jit(
    stem: str,
    *,
    find_prebuilt_fn: Callable[[str], pathlib.Path | None],
    force_jit_fn: Callable[[], bool],
    jit_build: Callable[[], typing.Any],
    register_fakes: Callable[[], None],
) -> None:
    """Run the prebuilt-or-JIT decision with digest check, then register fakes."""
    import torch  # noqa: PLC0415

    path = None if force_jit_fn() else find_prebuilt_fn(stem)

    if path is not None and binary_matches_sources(stem, path):
        try:
            add_torch_dll_directory()
            torch.ops.load_library(str(path))
        except Exception as exc:
            print(  # noqa: T201
                f"Warning: failed to load prebuilt {path.name} ({exc}); "
                "falling back to JIT compilation.",
                file=sys.stderr,
            )
            jit_build()
    else:
        jit_build()
    register_fakes()
