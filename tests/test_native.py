"""
Platform details of the extension builds: compiler flags and library names.

The Windows branches cannot run on Linux; these tests select them by
patching the platform flag and check the flags each compiler receives.
"""

from __future__ import annotations

import pytest
from torchmatch import _native

_DEFINE = "TORCH_TARGET_VERSION=0x020a000000000000"


def test_gcc_flags(monkeypatch):
    monkeypatch.setattr(_native, "IS_WINDOWS", False)
    assert _native.cxx_flags() == ["-O3", "-std=c++20"]
    assert _native.cxx_flags(avx2=True, precise_fp=True, defines=[_DEFINE]) == [
        "-O3",
        "-std=c++20",
        "-mavx2",
        "-mfma",
        "-fno-fast-math",
        f"-D{_DEFINE}",
    ]


def test_msvc_flags(monkeypatch):
    monkeypatch.setattr(_native, "IS_WINDOWS", True)
    flags = _native.cxx_flags(avx2=True, precise_fp=True, defines=[_DEFINE])
    assert flags[:2] == ["/O2", "/std:c++20"]
    assert f"/D{_DEFINE}" in flags
    assert "/DNOMINMAX" in flags
    # No GCC-only flag reaches cl.exe, which would ignore or reject it.
    assert not [f for f in flags if f.startswith("-")]


@pytest.mark.parametrize("suffix", [".so", ".abi3.so", ".pyd", ".dll"])
def test_find_library_accepts_each_platform_suffix(tmp_path, suffix):
    (tmp_path / "_x_impl.lib").write_text("")
    (tmp_path / "_x_impl.exp").write_text("")
    assert _native.find_library(tmp_path, "_x_impl") is None
    path = tmp_path / f"_x_impl{suffix}"
    path.write_text("")
    assert _native.find_library(tmp_path, "_x_impl") == path


def test_dll_directory_is_a_no_op_off_windows(monkeypatch):
    monkeypatch.setattr(_native, "IS_WINDOWS", False)
    _native.add_torch_dll_directory.cache_clear()
    _native.add_torch_dll_directory()
    assert _native._dll_handles == []
