"""
Cases of the Triton JV solver, run on CPU tensors under ``TRITON_INTERPRET=1``.

``test_triton_interpret.py`` runs this file in a subprocess, since the
interpreter is chosen when Triton is imported. Each case prints one JSON
line ``{"case": ..., "ok": ..., "detail": ...}``; the test asserts on them.
The reference is the CPU solver's optimum (allowed-match count and cost).
"""

from __future__ import annotations

import json
import math
import os
import sys

if os.environ.get("TRITON_INTERPRET") != "1":
    sys.exit("run with TRITON_INTERPRET=1")

import torch
from torchmatch.assignment._triton import jonker

ops = torch.ops.assignment


def _total(cost: torch.Tensor, row_to_col: torch.Tensor) -> tuple[int, float]:
    ok = row_to_col >= 0
    picked = cost.double().gather(1, row_to_col.clamp(min=0)[:, None])[:, 0]
    return int(ok.sum()), float(picked[ok].sum())


def _valid(cost: torch.Tensor, row_to_col: torch.Tensor) -> bool:
    cols = row_to_col[row_to_col >= 0]
    if cols.unique().numel() != cols.numel():
        return False
    picked = cost.gather(1, row_to_col.clamp(min=0)[:, None])[:, 0]
    return bool(torch.isfinite(picked[row_to_col >= 0]).all())


def _report(case: str, ok: bool, detail: object = "") -> None:
    print(json.dumps({"case": case, "ok": bool(ok), "detail": str(detail)}), flush=True)


def _parity(case: str, cost: torch.Tensor) -> None:
    got = jonker.jonker_single(cost)
    ref = ops.jonker_dense(cost)
    a, b = _total(cost, got), _total(cost, ref)
    tol = 1e-4 if cost.dtype == torch.float32 else 1e-9
    ok = (
        a[0] == b[0]
        and abs(a[1] - b[1]) <= tol * max(1.0, abs(b[1]))
        and _valid(cost, got)
    )
    _report(case, ok, (a, b))


def _expect_error(case: str, cost: torch.Tensor, match: str) -> None:
    try:
        jonker.jonker_single(cost)
    except RuntimeError as exc:
        _report(case, match in str(exc), exc)
    else:
        _report(case, False, "no error")


def main() -> None:
    g = torch.Generator().manual_seed(0)
    for n, m in [(1, 1), (5, 5), (4, 9), (9, 4), (16, 16), (12, 30), (30, 12)]:
        cost = torch.rand(n, m, generator=g)
        _parity(f"uniform {n}x{m}", cost)
        gated = cost.masked_fill(torch.rand(n, m, generator=g) < 0.5, math.inf)
        _parity(f"forbidden {n}x{m}", gated)
    _parity("ties 12x12", torch.randint(0, 3, (12, 12), generator=g).float())
    _parity("negative 10x14", torch.rand(10, 14, generator=g) * 6 - 5)
    _parity("float64 11x11", torch.rand(11, 11, generator=g, dtype=torch.float64))
    _parity("all forbidden 3x4", torch.full((3, 4), math.inf))
    only = torch.full((6, 6), math.inf)
    only[:, 0] = 0.5
    _parity("one allowed column 6x6", only)
    # Above 1024 columns the column selection is one fused reduction.
    _parity("wide 2x1100", torch.rand(2, 1100, generator=g))
    _parity("non-contiguous 7x5", torch.rand(5, 7, generator=g).t())

    _expect_error("NaN raises", torch.tensor([[1.0, math.nan], [0.0, 1.0]]), "NaN")
    _expect_error("-inf raises", torch.tensor([[1.0, -math.inf], [0.0, 1.0]]), "-inf")
    _expect_error(
        "overflow raises",
        torch.tensor([[-2e38, math.inf], [0.0, 0.0]], dtype=torch.float32),
        "sentinel",
    )
    # Finite float32 sentinel (2.8e38), but reduced search distance overflows
    # float32 during Dijkstra augmentation.
    _expect_error(
        "search distance overflow raises",
        torch.tensor(
            [
                [-7e37, -7e37, math.inf, math.inf],
                [-7e37, math.inf, math.inf, math.inf],
                [-7e37, math.inf, math.inf, math.inf],
                [-7e37, math.inf, math.inf, math.inf],
            ],
            dtype=torch.float32,
        ),
        "sentinel",
    )

    # Without the host check (as under compile tracing or CUDA graph
    # capture), an invalid problem returns -1 in every row, and the others
    # are solved as usual.
    batch = torch.rand(4, 5, 6, generator=g, dtype=torch.float64)
    batch[1, 2, 3] = math.nan
    batch[3, 0, 0] = -math.inf
    out = jonker.jonker_batch(batch, check=False)
    invalid_ok = out[1].tolist() == [-1] * 5 and out[3].tolist() == [-1] * 5
    valid_ok = all(torch.equal(out[b], ops.jonker_dense(batch[b])) for b in (0, 2))
    _report("unchecked invalid problems", invalid_ok and valid_ok, out.tolist())

    tall = torch.rand(3, 7, 4, generator=g)
    tall[0, 1, 2] = math.nan
    out = jonker.jonker_batch(tall, check=False)
    _report("unchecked invalid tall problem", out[0].tolist() == [-1] * 7, out.tolist())

    # One sentinel per problem: each problem's float32 range keeps its own
    # sentinel finite, where the batch's range would not.
    per_problem = torch.tensor(
        [[[-1e38, math.inf], [0.0, 0.0]], [[1e38, math.inf], [0.0, 0.0]]],
        dtype=torch.float32,
    )
    out = jonker.jonker_batch(per_problem)
    same = all(torch.equal(out[b], ops.jonker_dense(per_problem[b])) for b in range(2))
    _report("sentinel per problem", same, out.tolist())

    empty = jonker.jonker_batch(torch.zeros(0, 3, 3))
    _report("empty batch", empty.shape == (0, 3), empty.shape)
    _report(
        "empty columns",
        jonker.jonker_single(torch.zeros(3, 0)).tolist() == [-1, -1, -1],
    )


if __name__ == "__main__":
    main()
