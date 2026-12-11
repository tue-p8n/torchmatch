"""Build-cache integrity: source digests, content-addressed JIT, and ops alias."""

from __future__ import annotations

import fnmatch
import os
import pathlib
import tomllib

import pytest
import torchmatch
from torchmatch import _abi as abi
from torchmatch import _native as native
from torchmatch import _source_digest as sd


@pytest.fixture(autouse=True)
def _isolated_extensions_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "torch_extensions"))


@pytest.fixture
def source_tree(tmp_path):
    """A package directory with one extension's sources under ``ext/``."""
    root = tmp_path / "pkg"
    (root / "ext" / "nested").mkdir(parents=True)
    (root / "ext" / "op.cpp").write_text("int f() { return 1; }\n")
    (root / "ext" / "nested" / "helper.h").write_text("#pragma once\n")
    (root / "ext" / "notes.txt").write_text("not a source file\n")
    return root


def _digest(root: pathlib.Path) -> str | None:
    return sd.source_digest(root, source_dirs=("ext",))


def _write_binary(path: pathlib.Path, digest: str | None) -> pathlib.Path:
    marker = b"" if digest is None else sd.DIGEST_MARKER + digest.encode() + b"\0"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF padding " + marker + b" trailing bytes")
    return path


def test_abi_constants_are_consistent():
    assert abi.TORCH_TARGET_DEFINE == "TORCH_TARGET_VERSION=0x020a000000000000"
    assert abi.PY_LIMITED_API_DEFINE == "Py_LIMITED_API=0x030c0000"
    assert abi.TORCH_TARGET_FLAG == "-DTORCH_TARGET_VERSION=0x020a000000000000"
    assert abi.PY_LIMITED_API_FLAG == "-DPy_LIMITED_API=0x030c0000"


def test_transport_ops_forwards_to_matrix_ops():
    assert (
        torchmatch.transport.ops.log_sinkhorn
        is torchmatch.transport.matrix.ops.log_sinkhorn
    )
    assert "log_sinkhorn" in dir(torchmatch.transport.ops)


def test_digest_ignores_timestamps(source_tree):
    before = _digest(source_tree)
    os.utime(source_tree / "ext" / "op.cpp", (0, 0))
    assert _digest(source_tree) == before


def test_digest_tracks_sources_and_headers_only(source_tree):
    base = _digest(source_tree)
    (source_tree / "ext" / "notes.txt").write_text("edited\n")
    assert _digest(source_tree) == base

    (source_tree / "ext" / "nested" / "helper.h").write_text("#pragma once\n// x\n")
    header_edit = _digest(source_tree)
    assert header_edit != base

    (source_tree / "ext" / "op.cpp").write_text("int f() { return 2; }\n")
    assert _digest(source_tree) not in {base, header_edit}


def test_digest_skips_hidden_files(source_tree):
    base = _digest(source_tree)
    (source_tree / "ext" / ".#op.cpp").write_text("lock file\n")
    assert _digest(source_tree) == base


def test_digest_inputs_are_all_shipped():
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "sources" / "torchmatch"
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text())
    patterns = pyproject["tool"]["setuptools"]["package-data"]["torchmatch"]

    for stem, dirs in sd.EXTENSION_SOURCE_DIRS.items():
        assert sd.source_digest(pkg_dir, stem) is not None
        for rel_dir in dirs:
            for path in (pkg_dir / rel_dir).rglob("*"):
                if path.is_file() and path.suffix in sd._SOURCE_SUFFIXES:
                    rel = path.relative_to(pkg_dir).as_posix()
                    assert any(fnmatch.fnmatch(rel, pat) for pat in patterns), (
                        f"{rel} is hashed by _source_digest but missing from "
                        "pyproject.toml package-data"
                    )


def test_read_embedded_digest_roundtrip(tmp_path):
    expected = "sha256_" + "a" * 64
    stamped = _write_binary(tmp_path / "stamped.so", expected)
    unstamped = _write_binary(tmp_path / "unstamped.so", None)

    assert sd.read_embedded_digest(stamped) == expected
    assert sd.read_embedded_digest(unstamped) is None
    assert sd.read_embedded_digest(tmp_path / "missing.so") is None


def test_binary_matches_sources_skips_mismatch(source_tree, capsys):
    expected = _digest(source_tree)
    assert expected is not None
    good = _write_binary(source_tree / "_good.so", expected)
    stale = _write_binary(source_tree / "_stale.so", "sha256_" + "0" * 64)
    unstamped = _write_binary(source_tree / "_unstamped.so", None)

    assert sd.source_digest(source_tree, source_dirs=("ext",)) == expected
    assert sd.read_embedded_digest(good) == expected

    # Simulate an EXTENSION_SOURCE_DIRS stem by passing the real package stem
    # against a mismatched binary.
    assert not native.binary_matches_sources(
        "_assignment_cpu_impl", stale, native.PACKAGE_DIR
    )
    assert "falling back to JIT compilation" in capsys.readouterr().err
    assert not native.binary_matches_sources(
        "_assignment_cpu_impl", unstamped, native.PACKAGE_DIR
    )
    assert "no source digest" in capsys.readouterr().err


def test_jit_load_uses_content_addressed_directory_and_verifies_digest(
    monkeypatch, source_tree
):
    from torch.utils import cpp_extension

    expected = _digest(source_tree)
    assert expected is not None
    calls: list[dict[str, object]] = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        build_dir = pathlib.Path(kwargs["build_directory"])
        name = str(kwargs["name"])
        flag = sd.digest_define(expected)
        assert flag in kwargs["extra_cflags"]
        _write_binary(build_dir / f"{name}.so", expected)

    monkeypatch.setattr(cpp_extension, "load", fake_load)

    binary = native.jit_load(
        "_custom_impl",
        name="torchmatch_custom",
        sources=[source_tree / "ext" / "op.cpp"],
        extra_include_paths=[source_tree / "ext"],
        package_dir=source_tree,
        source_dirs=("ext",),
    )

    assert binary.exists()
    assert binary.parent.parent == native.jit_build_root()
    assert binary.parent.name.startswith("torchmatch_custom_")
    assert len(calls) == 1
