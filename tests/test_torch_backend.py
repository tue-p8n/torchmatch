"""The PyTorch JV solver (``backend="torch"``) on the CPU."""

from __future__ import annotations

import math
import warnings

import pytest
import torch
from torchmatch.assignment import _torch, solve

ops = torch.ops.assignment


def _total(cost: torch.Tensor, row_to_col: torch.Tensor) -> tuple[int, float]:
    ok = row_to_col >= 0
    picked = cost.double().gather(1, row_to_col.clamp(min=0)[:, None])[:, 0]
    return int(ok.sum()), float(picked[ok].sum())


def _gated(shape, seed, *, dtype=torch.float64, forbid=0.3):
    g = torch.Generator().manual_seed(seed)
    cost = torch.rand(shape, generator=g, dtype=torch.float64) * 4 - 1
    gate = torch.rand(shape, generator=g) < forbid
    return cost.masked_fill(gate, math.inf).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(1, 1), (5, 5), (4, 9), (9, 4), (16, 16), (3, 40)])
def test_eager_matches_cpu_optimum(shape, dtype):
    cost = _gated(shape, seed=shape[0] * 50 + shape[1], dtype=dtype)
    got = _total(cost, _torch.jonker_single(cost))
    ref = _total(cost, ops.jonker_dense(cost))
    assert got[0] == ref[0]
    assert got[1] == pytest.approx(ref[1], abs=1e-4 if dtype == torch.float32 else 1e-9)


def test_batch_each_problem_optimal():
    costs = torch.stack([_gated((6, 8), seed=s) for s in range(5)])
    out = _torch.jonker_batch(costs)
    for b in range(costs.size(0)):
        assert _total(costs[b], out[b]) == pytest.approx(
            _total(costs[b], ops.jonker_dense(costs[b]))
        )


def test_backend_torch_through_solve():
    cost = _gated((7, 10), seed=3)
    assert _total(cost, solve(cost, backend="torch")) == pytest.approx(
        _total(cost, ops.jonker_dense(cost))
    )
    matches, unmatched_rows, unmatched_cols = solve(cost, backend="torch", unpack=True)
    assert matches.size(0) + unmatched_rows.numel() == 7
    assert matches.size(0) + unmatched_cols.numel() == 10


@pytest.mark.parametrize("bad", [math.nan, -math.inf])
def test_invalid_costs_raise(bad):
    cost = torch.rand(4, 4)
    cost[1, 2] = bad
    with pytest.raises(RuntimeError, match="NaN" if math.isnan(bad) else "-inf"):
        _torch.jonker_single(cost)


def test_overflow_raises():
    cost = torch.tensor([[-2e38, math.inf], [0.0, 0.0]], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="sentinel"):
        _torch.jonker_single(cost)


def test_without_check_an_invalid_problem_returns_minus_one():
    costs = torch.rand(3, 4, 5, dtype=torch.float64)
    costs[1, 0, 0] = math.nan
    out = _torch.jonker_batch(costs, check=False)
    assert out[1].tolist() == [-1] * 4
    for b in (0, 2):
        assert torch.equal(out[b], ops.jonker_dense(costs[b]))


def test_sentinel_is_per_problem():
    costs = torch.tensor(
        [[[-1e38, math.inf], [0.0, 0.0]], [[1e38, math.inf], [0.0, 0.0]]],
        dtype=torch.float32,
    )
    out = _torch.jonker_batch(costs)
    for b in range(2):
        assert torch.equal(out[b], ops.jonker_dense(costs[b]))


def test_empty_shapes():
    assert _torch.jonker_batch(torch.zeros(0, 3, 3)).shape == (0, 3)
    assert _torch.jonker_single(torch.zeros(0, 3)).shape == (0,)
    assert _torch.jonker_single(torch.zeros(3, 0)).tolist() == [-1, -1, -1]


@pytest.mark.timeout(600)
def test_loop_mode_matches_eager_and_warns_once(monkeypatch):
    monkeypatch.delenv("TORCHMATCH_NO_EXPERIMENTAL_WARNING", raising=False)
    monkeypatch.setattr(_torch, "_warned", False)
    costs = torch.stack([_gated((5, 7), seed=s) for s in range(3)])
    with pytest.warns(UserWarning, match="while_loop"):
        looped = _torch.jonker_batch(costs, mode="loop")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _torch.jonker_batch(costs, mode="loop")
    assert torch.equal(looped, _torch.jonker_batch(costs))


@pytest.mark.timeout(600)
def test_loop_mode_compiles_fullgraph_without_check():
    costs = torch.stack([_gated((4, 6), seed=s) for s in range(2)])
    costs[1, 0, 0] = math.nan
    compiled = torch.compile(
        lambda c: _torch.jonker_batch(c, mode="loop", check=False), fullgraph=True
    )
    out = compiled(costs)
    assert out[1].tolist() == [-1] * 4
    assert torch.equal(out[0], ops.jonker_dense(costs[0]))
