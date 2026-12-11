"""Tests for the torchmatch.assignment.solve dispatcher."""

from __future__ import annotations

import types as _types

import pytest
import torch
import torchmatch
from torchmatch.assignment import Backend, solve

gpu = pytest.mark.gpu


def test_backend_enum_members():
    assert Backend.AUTO == "auto"
    assert Backend.JONKER == "jonker"
    assert Backend.MUNKRES == "munkres"
    assert Backend.LAWLER == "lawler"
    assert Backend.HYBRID == "hybrid"
    assert Backend.GREEDY == "greedy"
    assert Backend.TORCH == "torch"


def test_backend_string_coercion_unknown_raises():
    with pytest.raises(
        ValueError, match=r"torchmatch\.assignment\.solve: unknown backend"
    ):
        solve(torch.zeros(2, 2), backend="not_a_backend")


def test_solve_callable():
    assert callable(solve)
    # The package re-exports the assignment sub-package.
    assert torchmatch.assignment.solve is solve


@pytest.fixture
def record_ops(monkeypatch):
    """Patch torchmatch.assignment._solve._OPS with stubs that record their calls."""
    from torchmatch.assignment import _solve as solve_mod

    calls: list[tuple[str, tuple]] = []

    def _stub(name):
        def _fn(*args, **_kwargs):
            calls.append((name, args))
            cost = args[0]
            if cost.ndim == 2:
                return torch.zeros(cost.size(0), dtype=torch.long, device=cost.device)
            return torch.zeros(
                cost.size(0), cost.size(1), dtype=torch.long, device=cost.device
            )

        return _fn

    fake = _types.SimpleNamespace(
        **{
            name: _stub(name)
            for name in (
                "jonker_dense",
                "jonker_dense_batch",
                "jonker_dense_batch_unpacked",
                "munkres",
                "lawler",
                "hybrid",
                "greedy",
                "torch_batch",
            )
        }
    )
    monkeypatch.setattr(solve_mod, "_OPS", fake)
    return calls


def test_validate_rejects_ndim():
    with pytest.raises(ValueError, match=r"cost\.ndim must be 2 or 3"):
        solve(torch.zeros(4), backend="jonker")
    with pytest.raises(ValueError, match=r"cost\.ndim must be 2 or 3"):
        solve(torch.zeros(2, 2, 2, 2), backend="jonker")


def test_validate_rejects_dtype():
    with pytest.raises(ValueError, match=r"cost\.dtype must be float32 or float64"):
        solve(torch.zeros(2, 2, dtype=torch.int32), backend="jonker")


def test_validate_rejects_nan():
    bad = torch.zeros(2, 2)
    bad[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="cost contains NaN"):
        solve(bad, backend="jonker")


def test_validate_rejects_neg_inf():
    bad = torch.zeros(2, 2)
    bad[0, 0] = float("-inf")
    with pytest.raises(RuntimeError, match="cost contains -inf"):
        solve(bad, backend="jonker")


def test_validate_accepts_pos_inf():
    cost = torch.zeros(2, 2)
    cost[0, 0] = float("inf")
    # Validation must pass; dispatch downstream returns a tensor.
    out = solve(cost, backend="jonker")
    assert out.shape == (2,)


def test_route_cpu_jonker_2d_square_uses_dense(record_ops):
    solve(torch.zeros(16, 16), backend="jonker")
    assert record_ops[-1][0] == "jonker_dense"


def test_route_cpu_jonker_2d_rectangular_uses_dense(record_ops):
    solve(torch.zeros(8, 16), backend="jonker")
    assert record_ops[-1][0] == "jonker_dense"


def test_route_cpu_jonker_2d_tiny_uses_dense(record_ops):
    solve(torch.zeros(3, 3), backend="jonker")
    assert record_ops[-1][0] == "jonker_dense"


def test_route_cpu_jonker_3d_square_uses_dense_batch(record_ops):
    solve(torch.zeros(4, 8, 8), backend="jonker")
    assert record_ops[-1][0] == "jonker_dense_batch"


def test_route_cpu_jonker_3d_rectangular_uses_dense_batch(record_ops):
    solve(torch.zeros(4, 8, 12), backend="jonker")
    assert record_ops[-1][0] == "jonker_dense_batch"


@pytest.mark.parametrize("n", [8, 32, 64])
def test_cpu_jonker_2d_optimal(ref_cost, n):
    torch.manual_seed(n)
    cost = torch.rand(n, n, dtype=torch.float64)
    row_to_col = solve(cost, backend="jonker")
    matched = row_to_col >= 0
    rows = torch.arange(n)
    got = float(cost[rows[matched], row_to_col[matched]].sum())
    ref = ref_cost(cost)
    assert abs(got - ref) < 1e-9


def test_route_munkres_cpu_errors():
    with pytest.raises(ValueError, match="munkres needs a CUDA tensor"):
        solve(torch.zeros(4, 4), backend="munkres")


def test_route_lawler_cpu_errors():
    with pytest.raises(ValueError, match="lawler needs a CUDA tensor"):
        solve(torch.zeros(4, 4), backend="lawler")


def test_route_hybrid_cpu_errors():
    with pytest.raises(ValueError, match="hybrid needs a CUDA tensor"):
        solve(torch.zeros(4, 4), backend="hybrid")


@gpu
@pytest.mark.parametrize("name", ["munkres", "lawler", "hybrid"])
def test_route_primed_2d_calls_op(record_ops, name):
    solve(torch.zeros(8, 8, device="cuda"), backend=name)
    assert record_ops[-1][0] == name


@gpu
def test_route_munkres_3d_loops(record_ops):
    solve(torch.zeros(3, 4, 4, device="cuda"), backend="munkres")
    names = [c[0] for c in record_ops]
    assert names.count("munkres") == 3


@gpu
@pytest.mark.parametrize("name", ["munkres", "lawler", "hybrid"])
@pytest.mark.parametrize("shape", [(8, 8), (32, 32), (20, 50), (50, 20)])
def test_cuda_primed_2d_optimal(ref_cost, name, shape):
    torch.manual_seed(shape[0] * 100 + shape[1])
    cost = torch.rand(*shape, dtype=torch.float32, device="cuda")
    row_to_col = solve(cost, backend=name)
    matched = row_to_col >= 0
    rows = torch.arange(shape[0], device="cuda")
    got = float(cost[rows[matched], row_to_col[matched]].sum().cpu())
    ref = ref_cost(cost.cpu().double())
    assert abs(got - ref) < 1e-4


@gpu
@pytest.mark.parametrize("shape", [(8, 8), (30, 100), (100, 30), (300, 300)])
def test_cuda_jonker_2d_on_device_optimal(ref_cost, shape):
    torch.manual_seed(shape[0])
    cost = torch.rand(*shape, dtype=torch.float64, device="cuda")
    row_to_col = solve(cost, backend="jonker", same_device=True)
    assert row_to_col.device.type == "cuda"
    matched = row_to_col >= 0
    rows = torch.arange(shape[0], device="cuda")
    got = float(cost[rows[matched], row_to_col[matched]].sum().cpu())
    assert abs(got - ref_cost(cost.cpu())) < 1e-9


@gpu
@pytest.mark.parametrize("shape", [(3, 4, 4), (3, 16, 16), (3, 64, 64), (2, 8, 12)])
def test_cuda_jonker_3d_on_device_optimal(ref_cost, shape):
    torch.manual_seed(shape[1])
    costs = torch.rand(*shape, dtype=torch.float32, device="cuda")
    out = solve(costs, backend="jonker", same_device=True)
    for b in range(shape[0]):
        cb = costs[b]
        ob = out[b]
        matched = ob >= 0
        rows = torch.arange(shape[1], device="cuda")
        got = float(cb[rows[matched], ob[matched]].sum().cpu())
        ref = ref_cost(cb.cpu().double())
        assert abs(got - ref) < 1e-3


def test_auto_cpu_2d_uses_jonker(record_ops):
    solve(torch.zeros(16, 16))
    assert record_ops[-1][0] == "jonker_dense"


def test_auto_cpu_3d_square_uses_dense_batch(record_ops):
    solve(torch.zeros(2, 8, 8))
    assert record_ops[-1][0] == "jonker_dense_batch"


def test_auto_cpu_3d_rect_uses_dense_batch(record_ops):
    solve(torch.zeros(2, 8, 12))
    assert record_ops[-1][0] == "jonker_dense_batch"


@gpu
@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((8, 8), "jonker_dense"),  # small: round trip
        ((128, 128), "jonker_dense"),  # square: round trip
        ((128, 512), "jonker_dense_gpu"),  # wide and large: on the device
        ((2, 16, 16), "jonker_dense_batch"),  # small batch: round trip
        ((64, 32, 32), "jonker_dense_batch_gpu"),  # many large problems
        ((3, 8, 12), "jonker_dense_batch_gpu"),  # rectangular batch
    ],
)
def test_auto_cuda_routes(record_ops, shape, expected):
    solve(torch.zeros(*shape, device="cuda"))
    name, args = record_ops[-1]
    on_device = args[0].device.type == "cuda"
    assert (f"{name}_gpu" if on_device else name) == expected


@gpu
def test_auto_cuda_same_device_stays_on_device(record_ops):
    solve(torch.zeros(8, 8, device="cuda"), same_device=True)
    name, args = record_ops[-1]
    assert name == "jonker_dense"
    assert args[0].device.type == "cuda"


def test_unpack_2d_tight():
    cost = torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.5, 6.0]], dtype=torch.float64)
    out = solve(cost, backend="jonker", unpack=True)
    matches, ur, uc = out
    # Two rows, three cols: K = min(N, M) = 2 matched, 0 unmatched rows,
    # 1 unmatched col.
    assert matches.shape == (2, 2)
    assert ur.shape == (0,)
    assert uc.shape == (1,)


def test_unpack_3d_native_cpu_jonker_matches_packed():
    torch.manual_seed(0)
    costs = torch.rand(3, 6, 6, dtype=torch.float64)
    packed = solve(costs, backend="jonker")
    matches, _ur, _uc, n_matched = solve(costs, backend="jonker", unpack=True)
    for b in range(3):
        k = int(n_matched[b])
        rows = matches[b, :k, 0]
        cols = matches[b, :k, 1]
        assert torch.equal(packed[b, rows], cols)


def test_unpack_3d_derived_matches_native():
    torch.manual_seed(1)
    costs = torch.rand(2, 5, 7, dtype=torch.float64)
    native = solve(costs, backend="jonker", unpack=True)
    from torchmatch.assignment import _solve as solve_mod

    solve_mod._ALLOW_NATIVE_UNPACK = False
    try:
        derived = solve(costs, backend="jonker", unpack=True)
    finally:
        solve_mod._ALLOW_NATIVE_UNPACK = True
    assert torch.equal(native[3], derived[3])  # n_matched
    for b in range(costs.size(0)):
        k = int(native[3][b])
        # Compare sorted (matched_row, matched_col) pairs.
        nat_pairs = native[0][b, :k].sort(dim=0).values
        der_pairs = derived[0][b, :k].sort(dim=0).values
        assert torch.equal(nat_pairs, der_pairs)


def test_auto_determinism(record_ops):
    cost = torch.zeros(8, 8)
    solve(cost)
    first = record_ops[-1][0]
    solve(cost)
    second = record_ops[-1][0]
    assert first == second


@pytest.mark.parametrize("shape", [(2, 8, 8), (2, 8, 12)])
def test_cpu_jonker_3d_optimal(ref_cost, shape):
    torch.manual_seed(0)
    costs = torch.rand(*shape, dtype=torch.float64)
    out = solve(costs, backend="jonker")
    assert out.shape == (shape[0], shape[1])
    for b in range(shape[0]):
        cb = costs[b]
        ob = out[b]
        matched = ob >= 0
        rows = torch.arange(shape[1])
        got = float(cb[rows[matched], ob[matched]].sum())
        ref = ref_cost(cb)
        assert abs(got - ref) < 1e-9
