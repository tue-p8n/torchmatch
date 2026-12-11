"""CUDA graph capture of the Triton GPU solvers.

``munkres``, ``lawler``, and ``hybrid`` read flags back to the host between
steps, which is illegal during stream capture, so each raises a clear
``RuntimeError`` when called inside ``torch.cuda.graph``. The Triton JV op
has no host read on its device path: under capture it skips the flag check,
records its single kernel, and returns ``-1`` in every row of an invalid
problem on replay.

Each case runs in a subprocess with a hard wall-clock timeout rather than
calling ``torch.cuda.graph(...)`` in-process: a regression in a guard means
the op proceeds into a host sync mid-capture, which can hang the CUDA driver.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.timeout(180)

_GUARD_SCRIPT = textwrap.dedent(
    """
    import sys

    import torch
    import torchmatch.assignment  # noqa: F401  (eager extension load)

    cost = torch.rand(8, 8, device="cuda", dtype=torch.float32)
    # Warm up outside capture, so that no compilation happens inside it.
    torch.ops.assignment.{op}(cost)
    static_cost = cost.clone()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.ops.assignment.{op}(static_cost)
    except RuntimeError as exc:
        message = str(exc)
        if "CUDA graph capture" in message and {op!r} in message:
            print("GUARD_RAISED_OK")
        else:
            print(f"GUARD_RAISED_WRONG_MESSAGE: {{message}}")
        sys.exit(0)
    else:
        print("GUARD_DID_NOT_RAISE")
        sys.exit(1)
    """
)

_CAPTURE_SCRIPT = textwrap.dedent(
    """
    import torch
    import torchmatch.assignment  # noqa: F401  (eager extension load)

    ops = torch.ops.assignment
    g = torch.Generator().manual_seed(0)
    static = torch.rand(4, 12, 20, generator=g).cuda()
    ops.jonker_dense_batch(static)  # warm up outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ops.jonker_dense_batch(static)
    fresh = torch.rand(4, 12, 20, generator=g)
    fresh[2, 3, 4] = float("nan")
    static.copy_(fresh.cuda())
    graph.replay()
    torch.cuda.synchronize()
    valid = [0, 1, 3]
    expected = ops.jonker_dense_batch(fresh[valid])
    assert torch.equal(out[valid].cpu(), expected), (out, expected)
    assert out[2].tolist() == [-1] * 12, out[2]
    print("CAPTURE_OK")
    """
)


def _run(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["hybrid", "lawler", "munkres"])
def test_op_rejects_cuda_graph_capture(op: str) -> None:
    result = _run(_GUARD_SCRIPT.format(op=op))
    combined = f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "GUARD_RAISED_OK" in result.stdout, combined
    assert result.returncode == 0, combined


@pytest.mark.gpu
def test_jonker_dense_batch_captures_and_flags_invalid_problems() -> None:
    result = _run(_CAPTURE_SCRIPT)
    combined = f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "CAPTURE_OK" in result.stdout, combined
    assert result.returncode == 0, combined
