"""
The Triton solvers on a GPU, and the lazy import that guards them.

Tests marked ``gpu`` need a CUDA device with a working Triton and are
skipped elsewhere, CI included; the persistent Munkres, Lawler, and Hybrid
kernels have no other test, since the Triton interpreter cannot run their
device-wide barriers.
"""

from __future__ import annotations

import math
import threading
import types

import pytest
import torch
from torchmatch.assignment import _gpu, solve
from torchmatch.assignment._validate import check_flags

ops = torch.ops.assignment


def _total(cost: torch.Tensor, row_to_col: torch.Tensor) -> tuple[int, float]:
    cost, row_to_col = cost.double().cpu(), row_to_col.cpu()
    ok = row_to_col >= 0
    picked = cost.gather(1, row_to_col.clamp(min=0)[:, None])[:, 0]
    return int(ok.sum()), float(picked[ok].sum())


def _gated(shape, seed, *, forbid=0.3, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    cost = torch.rand(shape, generator=g, dtype=torch.float64)
    return cost.masked_fill(torch.rand(shape, generator=g) < forbid, math.inf).to(dtype)


def _assert_optimal(cost, row_to_col, tol):
    got, ref = _total(cost, row_to_col), _total(cost, ops.jonker_dense(cost.cpu()))
    assert got[0] == ref[0]
    assert got[1] == pytest.approx(ref[1], abs=tol * max(1.0, abs(ref[1])))


# --------------------------------------------------------------- CPU only


def test_failed_triton_import_warns_once_and_disables(monkeypatch):
    monkeypatch.setattr(_gpu, "_jv_module", None)
    monkeypatch.setattr(_gpu, "_jv_failed", False)
    monkeypatch.setattr(_gpu, "TRITON_INSTALLED", True)
    monkeypatch.setattr(_gpu, "_warned", set())

    def _broken(_name):
        msg = "no triton here"
        raise ImportError(msg)

    monkeypatch.setattr(_gpu.importlib, "import_module", _broken)
    with pytest.warns(UserWarning, match="Triton solvers are unavailable"):
        assert _gpu.triton_jv() is None
    assert _gpu.triton_jv() is None  # no second warning, no second import


def test_missing_triton_warns_once(monkeypatch):
    monkeypatch.setattr(_gpu, "_jv_module", None)
    monkeypatch.setattr(_gpu, "_jv_failed", False)
    monkeypatch.setattr(_gpu, "TRITON_INSTALLED", False)
    monkeypatch.setattr(_gpu, "_warned", set())
    with pytest.warns(UserWarning, match="Triton is not installed"):
        assert _gpu.triton_jv() is None


def test_persistent_ops_are_registered():
    for name in ("munkres", "lawler", "hybrid"):
        op = getattr(ops, name).default
        assert torch.Tag.cudagraph_unsafe in op.tags
        with pytest.raises(RuntimeError, match="CUDA tensor"):
            getattr(ops, name)(torch.zeros(2, 2))


def test_check_flags_accepts_empty_batch():
    check_flags(torch.empty((0, 3), dtype=torch.int32))


def test_run_persistent_disables_triton_after_launch_failure(monkeypatch):
    def _broken_munkres(_cost):
        msg = "simulated triton compile failure"
        raise RuntimeError(msg)

    fake_triton = types.SimpleNamespace(munkres=_broken_munkres)

    monkeypatch.setattr(_gpu, "_jv_module", types.SimpleNamespace())
    monkeypatch.setattr(_gpu, "_jv_failed", False)
    monkeypatch.setattr(_gpu, "_warned", set())
    monkeypatch.setattr(_gpu, "_import_persistent", lambda _name: fake_triton)

    cost = torch.zeros(2, 2)
    with (
        pytest.warns(UserWarning, match="Triton solvers are unavailable"),
        pytest.raises(RuntimeError, match="Triton cannot run"),
    ):
        _gpu.run_persistent("munkres", cost)
    assert _gpu.triton_jv() is None

    # A second call must raise without warning or calling Triton again.
    with pytest.raises(RuntimeError, match="Triton cannot run"):
        _gpu.run_persistent("munkres", cost)


def test_run_persistent_re_raises_solver_errors_without_disabling_triton(monkeypatch):
    def _nan_munkres(_cost):
        msg = "munkres: cost matrix contains NaN"
        raise RuntimeError(msg)

    fake_triton = types.SimpleNamespace(munkres=_nan_munkres)
    monkeypatch.setattr(_gpu, "_jv_module", types.SimpleNamespace())
    monkeypatch.setattr(_gpu, "_jv_failed", False)
    monkeypatch.setattr(_gpu, "_warned", set())
    monkeypatch.setattr(_gpu, "_import_persistent", lambda _name: fake_triton)

    with pytest.raises(RuntimeError, match="munkres: cost matrix contains NaN"):
        _gpu.run_persistent("munkres", torch.zeros(2, 2))
    assert _gpu.triton_jv() is not None


# --------------------------------------------------------------- GPU


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(1, 1), (7, 7), (40, 300), (300, 40), (1, 2000)])
def test_jonker_dense_cuda_optimal(shape, dtype):
    cost = _gated(shape, seed=sum(shape), dtype=dtype)
    _assert_optimal(cost, ops.jonker_dense(cost.cuda()), 1e-4)


@pytest.mark.gpu
def test_jonker_dense_batch_cuda_any_layout():
    costs = torch.stack([_gated((20, 33), seed=s) for s in range(6)]).cuda()
    for view in (costs, costs.transpose(1, 2), costs[:, ::2, :]):
        out = ops.jonker_dense_batch(view)
        for b in range(view.size(0)):
            _assert_optimal(view[b].cpu(), out[b], 1e-4)


@pytest.mark.gpu
@pytest.mark.timeout(600)
def test_compile_fullgraph_solve_on_device():
    compiled = torch.compile(
        lambda c: solve(c, same_device=True), fullgraph=True, dynamic=False
    )
    for shape in [(30, 50), (50, 30), (4, 20, 20)]:
        cost = torch.rand(*shape).cuda()
        out = compiled(cost)
        if cost.ndim == 2:
            _assert_optimal(cost.cpu(), out, 1e-4)
        else:
            for b in range(cost.size(0)):
                _assert_optimal(cost[b].cpu(), out[b], 1e-4)
    bad = torch.rand(6, 6)
    bad[2, 2] = math.nan
    # Traced, the solver skips the host check: an invalid problem is -1.
    assert compiled(bad.cuda()).tolist() == [-1] * 6


@pytest.mark.gpu
@pytest.mark.timeout(600)
def test_compile_reduce_overhead_batch():
    compiled = torch.compile(ops.jonker_dense_batch, mode="reduce-overhead")
    costs = torch.rand(8, 16, 24).cuda()
    for _ in range(3):
        out = compiled(costs)
    assert torch.equal(out.cpu(), ops.jonker_dense_batch(costs.cpu()))


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["munkres", "lawler", "hybrid"])
def test_persistent_solvers_from_several_threads(name):
    op = getattr(ops, name)
    costs = [_gated((48, 48), seed=s) for s in range(8)]
    results: dict[int, torch.Tensor] = {}
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                results[i] = op(costs[i].cuda())
            stream.synchronize()
        except BaseException as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(costs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for i, cost in enumerate(costs):
        _assert_optimal(cost, results[i], 1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["munkres", "lawler", "hybrid"])
@pytest.mark.parametrize("bad", [math.nan, -math.inf])
def test_persistent_solvers_reject_invalid_costs(name, bad):
    cost = torch.rand(5, 5)
    cost[1, 1] = bad
    with pytest.raises(RuntimeError, match="NaN" if math.isnan(bad) else "-inf"):
        getattr(ops, name)(cost.cuda())


@pytest.mark.gpu
def test_failed_launch_falls_back_to_pytorch(monkeypatch):
    jv = _gpu.triton_jv()
    monkeypatch.setattr(_gpu, "_jv_failed", False)
    monkeypatch.setattr(_gpu, "_warned", set())

    def _broken_launch(_costs, **_kwargs):
        msg = "simulated compile failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(jv, "launch", _broken_launch)
    cost = _gated((12, 15), seed=1)
    with pytest.warns(UserWarning, match="Triton solvers are unavailable"):
        out = ops.jonker_dense(cost.cuda())
    assert out.device.type == "cuda"
    _assert_optimal(cost, out, 1e-4)
    # Disabled for the rest of the process: solve() now round-trips.
    assert _gpu.triton_jv() is None
