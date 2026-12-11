"""
The Triton JV solver under the Triton interpreter, on CPU tensors.

The interpreter runs each program of a launch one after another in NumPy,
so the JV kernel, which needs no barrier between programs, runs without a
GPU; this is how CI tests it. The persistent Munkres, Lawler, and Hybrid
kernels meet at device-wide barriers, which never complete when programs
run one after another, so they are tested on a GPU only (marker ``gpu``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading

import pytest
import torch

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(
        importlib.util.find_spec("triton") is None, reason="Triton not installed"
    ),
]

_SCRIPT = pathlib.Path(__file__).with_name("_triton_interpret_cases.py")


@pytest.fixture(scope="module")
def results() -> dict[str, dict]:
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=840,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    lines = [
        json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")
    ]
    return {line["case"]: line for line in lines}


_CASES = [
    *(
        f"{kind} {n}x{m}"
        for n, m in [(1, 1), (5, 5), (4, 9), (9, 4), (16, 16), (12, 30), (30, 12)]
        for kind in ("uniform", "forbidden")
    ),
    "ties 12x12",
    "negative 10x14",
    "float64 11x11",
    "all forbidden 3x4",
    "one allowed column 6x6",
    "wide 2x1100",
    "non-contiguous 7x5",
    "NaN raises",
    "-inf raises",
    "overflow raises",
    "search distance overflow raises",
    "unchecked invalid problems",
    "unchecked invalid tall problem",
    "sentinel per problem",
    "empty batch",
    "empty columns",
]


@pytest.mark.parametrize("case", _CASES)
def test_case(results, case):
    assert case in results, f"case did not run; got {sorted(results)}"
    assert results[case]["ok"], results[case]["detail"]


def test_workspace_cache_builds_distinct_keys_concurrently():
    from torchmatch.assignment._triton._persistent import WorkspaceCache

    both_entered = threading.Barrier(2, timeout=2.0)
    calls: list[tuple[int, int]] = []
    calls_lock = threading.Lock()

    def build(size: int, device: torch.device) -> tuple[int, int]:
        with calls_lock:
            calls.append((size, device.index))
        both_entered.wait()
        return (size, device.index)

    cache: WorkspaceCache[tuple[int, int]] = WorkspaceCache(build, capacity=4)
    out: dict[int, tuple[int, int]] = {}
    errors: list[BaseException] = []

    def worker(size: int) -> None:
        try:
            out[size] = cache.get(size, torch.device("cuda", 0))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(64,))
    t2 = threading.Thread(target=worker, args=(128,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors
    assert out == {64: (64, 0), 128: (128, 0)}
    assert sorted(calls) == [(64, 0), (128, 0)]


def test_workspace_cache_deduplicates_same_key_and_recovers_from_error():
    from torchmatch.assignment._triton._persistent import WorkspaceCache

    entered = threading.Event()
    release = threading.Event()
    attempts = 0

    def build(size: int, device: torch.device) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            entered.set()
            release.wait(timeout=2.0)
            msg = "transient build failure"
            raise RuntimeError(msg)
        return f"ws-{size}-{device.index}-{attempts}"

    cache: WorkspaceCache[str] = WorkspaceCache(build, capacity=4)
    results_out: list[str | BaseException] = []

    def worker() -> None:
        try:
            results_out.append(cache.get(32, torch.device("cuda", 0)))
        except BaseException as exc:
            results_out.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    assert entered.wait(timeout=2.0)
    t2.start()
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert attempts == 2
    assert any(isinstance(r, RuntimeError) for r in results_out)
    assert "ws-32-0-2" in results_out
    assert cache.get(32, torch.device("cuda", 0)) == "ws-32-0-2"
    assert attempts == 2


def test_lawler_zero_tolerance_scales_with_sentinel():
    from torchmatch.assignment._triton import lawler

    assert lawler._zero_tolerance(100.0, 64) == lawler.EPS_TIGHT
    large = lawler._zero_tolerance(3e11, 300)
    assert large > lawler.EPS_TIGHT
    assert large > 1e-4
