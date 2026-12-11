"""
Content digest of each native extension's source tree.

The digest identifies the exact sources a binary was compiled from. The build
stamps it into the binary as a marked string (see ``digest_define``), and the
loader reads it back from the file before loading, so a binary compiled from
other sources is never registered. The JIT build also uses it as the main
input to its content-addressed build directory.

Kept import-free (standard library only) so ``setup.py`` can load it without
importing the package or torch, the same way it reads ``_abi.py``.
"""

from __future__ import annotations

import hashlib
import mmap
import pathlib
import re

__all__ = [
    "DIGEST_MARKER",
    "EXTENSION_SOURCE_DIRS",
    "digest_define",
    "digest_define_kv",
    "read_embedded_digest",
    "source_digest",
]

# Source directories of each extension, relative to the package directory.
# Every file with a suffix in _SOURCE_SUFFIXES under these directories
# (recursively) feeds the digest, headers included. Hidden files (editor lock
# files such as ``.#ops.cpp``) are skipped, since the wheel never ships them.
EXTENSION_SOURCE_DIRS: dict[str, tuple[str, ...]] = {
    "_assignment_cpu_impl": ("assignment/cpu",),
    "_transport_cpu_impl": ("transport/matrix/cpu",),
}

_SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"})

# Prefix of the string each extension embeds; the digest follows it.
DIGEST_MARKER = b"torchmatch-source-digest:"
_DIGEST_DEFINE = "TORCHMATCH_SOURCE_DIGEST"
# The define's value must be a single preprocessor token that the C++ side can
# stringify, so it is an identifier: a fixed prefix plus the hex digest.
_DIGEST_PREFIX = "sha256_"
_EMBEDDED = re.compile(re.escape(DIGEST_MARKER) + rb"([A-Za-z0-9_]+)")


def source_digest(
    package_dir: pathlib.Path | str,
    stem: str | None = None,
    *,
    source_dirs: tuple[str, ...] | None = None,
) -> str | None:
    """
    SHA-256 over the sorted relative paths and contents of an extension's sources.

    Pass ``stem`` to use the directories registered in ``EXTENSION_SOURCE_DIRS``,
    or ``source_dirs`` explicitly. File timestamps never enter the digest.
    Returns ``None`` when the stem is unknown or none of its sources exist
    (a binary-only install), since there is then nothing to compare against.
    """
    if source_dirs is None:
        if stem is None or stem not in EXTENSION_SOURCE_DIRS:
            return None
        source_dirs = EXTENSION_SOURCE_DIRS[stem]
    root = pathlib.Path(package_dir)
    files = sorted(
        path
        for rel in source_dirs
        for path in (root / rel).rglob("*")
        if path.is_file()
        and path.suffix in _SOURCE_SUFFIXES
        and not path.name.startswith(".")
    )
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        rel_name = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        # Length-prefix both fields so no two different trees hash alike by
        # shifting bytes between a name and a file body.
        digest.update(len(rel_name).to_bytes(8, "little"))
        digest.update(rel_name)
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return f"{_DIGEST_PREFIX}{digest.hexdigest()}"


def digest_define_kv(digest: str) -> str:
    """Return the ``NAME=VALUE`` preprocessor definition for ``digest``."""
    return f"{_DIGEST_DEFINE}={digest}"


def digest_define(digest: str) -> str:
    """Return the compiler flag that stamps ``digest`` into the binary."""
    return f"-D{digest_define_kv(digest)}"


def read_embedded_digest(binary: pathlib.Path | str) -> str | None:
    """
    Read the source digest stamped into a compiled extension, without loading it.

    Returns ``None`` for a binary that carries no digest (built before the
    stamp existed, or not by this project's build).
    """
    try:
        with (
            pathlib.Path(binary).open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            match = _EMBEDDED.search(data)
            return match.group(1).decode() if match else None
    except (OSError, ValueError):
        return None
