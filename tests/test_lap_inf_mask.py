"""Uniform `+inf` mask + NaN / -inf rejection across every matching op."""

from __future__ import annotations

import pytest
import torch
import torchmatch  # noqa: F401  (eager extension load)
from _triton_guard import triton_kernel_compiles

# The CUDA ops are Triton kernels: they need a GPU on which Triton runs.
_CUDA = triton_kernel_compiles()

# (op_name, requires_cuda, ndim_in, square_only)
CPU_2D_OPS = [
    ("jonker_dense", False, 2, False),
]
CPU_3D_OPS = [
    ("jonker_dense_batch", False, 3, True),
]
CPU_3D_UNPACKED_OPS = [
    ("jonker_dense_batch_unpacked", False, 3, True),
]
CUDA_2D_OPS = [
    ("jonker_dense", True, 2, False),
    ("munkres", True, 2, False),
    ("lawler", True, 2, False),
    ("hybrid", True, 2, False),
]
CUDA_3D_OPS = [
    ("jonker_dense_batch", True, 3, False),
]

ALL_2D_OPS = CPU_2D_OPS + CUDA_2D_OPS
ALL_3D_PACKED_OPS = CPU_3D_OPS + CUDA_3D_OPS


def _op(name: str):
    return getattr(torch.ops.assignment, name)


def _to_device(c: torch.Tensor, requires_cuda: bool) -> torch.Tensor:
    return c.cuda() if requires_cuda else c


@pytest.mark.parametrize(("op_name", "requires_cuda", "_ndim", "_sq"), ALL_2D_OPS)
def test_2d_plus_inf_forbids_edge(op_name, requires_cuda, _ndim, _sq):
    if requires_cuda and not _CUDA:
        pytest.skip("needs a CUDA device with a working Triton")
    cost = torch.tensor([[1.0, float("inf")], [float("inf"), 1.0]])
    cost = _to_device(cost, requires_cuda)
    row_to_col = _op(op_name)(cost)
    assert row_to_col.cpu().tolist() == [0, 1], op_name


@pytest.mark.parametrize(
    ("op_name", "requires_cuda", "_ndim", "_sq"), ALL_3D_PACKED_OPS
)
def test_3d_plus_inf_forbids_edge(op_name, requires_cuda, _ndim, _sq):
    if requires_cuda and not _CUDA:
        pytest.skip("needs a CUDA device with a working Triton")
    cost = torch.tensor(
        [
            [[1.0, float("inf")], [float("inf"), 1.0]],
            [[2.0, float("inf")], [float("inf"), 3.0]],
        ]
    )
    cost = _to_device(cost, requires_cuda)
    out = _op(op_name)(cost)
    assert out.cpu().tolist() == [[0, 1], [0, 1]], op_name


@pytest.mark.parametrize(("op_name", "_rc", "_ndim", "_sq"), CPU_3D_UNPACKED_OPS)
def test_3d_unpacked_plus_inf_forbids_edge(op_name, _rc, _ndim, _sq):
    cost = torch.tensor(
        [
            [[1.0, float("inf")], [float("inf"), 1.0]],
            [[2.0, float("inf")], [float("inf"), 3.0]],
        ]
    )
    _matches, _ur, _uc, n_matched = _op(op_name)(cost)
    assert n_matched.tolist() == [2, 2], op_name


@pytest.mark.parametrize(("op_name", "requires_cuda", "_ndim", "_sq"), ALL_2D_OPS)
def test_2d_nan_rejected_at_op(op_name, requires_cuda, _ndim, _sq):
    if requires_cuda and not _CUDA:
        pytest.skip("needs a CUDA device with a working Triton")
    cost = torch.tensor([[1.0, float("nan")], [2.0, 3.0]])
    cost = _to_device(cost, requires_cuda)
    with pytest.raises(RuntimeError, match="NaN"):
        _op(op_name)(cost)


@pytest.mark.parametrize(("op_name", "requires_cuda", "_ndim", "_sq"), ALL_2D_OPS)
def test_2d_neg_inf_rejected_at_op(op_name, requires_cuda, _ndim, _sq):
    if requires_cuda and not _CUDA:
        pytest.skip("needs a CUDA device with a working Triton")
    cost = torch.tensor([[1.0, float("-inf")], [2.0, 3.0]])
    cost = _to_device(cost, requires_cuda)
    with pytest.raises(RuntimeError, match="-inf"):
        _op(op_name)(cost)


@pytest.mark.parametrize(
    ("op_name", "requires_cuda", "_ndim", "_sq"), ALL_3D_PACKED_OPS
)
def test_3d_nan_rejected_at_op(op_name, requires_cuda, _ndim, _sq):
    if requires_cuda and not _CUDA:
        pytest.skip("needs a CUDA device with a working Triton")
    cost = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[1.0, float("nan")], [3.0, 4.0]]])
    cost = _to_device(cost, requires_cuda)
    with pytest.raises(RuntimeError, match="NaN"):
        _op(op_name)(cost)


@pytest.mark.parametrize(
    ("op_name", "requires_cuda", "_ndim", "_sq"), ALL_3D_PACKED_OPS
)
def test_3d_neg_inf_rejected_at_op(op_name, requires_cuda, _ndim, _sq):
    if requires_cuda and not _CUDA:
        pytest.skip("needs a CUDA device with a working Triton")
    cost = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[1.0, float("-inf")], [3.0, 4.0]]])
    cost = _to_device(cost, requires_cuda)
    with pytest.raises(RuntimeError, match="-inf"):
        _op(op_name)(cost)


@pytest.mark.parametrize(("op_name", "_rc", "_ndim", "_sq"), CPU_3D_UNPACKED_OPS)
def test_3d_unpacked_nan_rejected_at_op(op_name, _rc, _ndim, _sq):
    cost = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[1.0, float("nan")], [3.0, 4.0]]])
    with pytest.raises(RuntimeError, match="NaN"):
        _op(op_name)(cost)


@pytest.mark.parametrize(("op_name", "_rc", "_ndim", "_sq"), CPU_3D_UNPACKED_OPS)
def test_3d_unpacked_neg_inf_rejected_at_op(op_name, _rc, _ndim, _sq):
    cost = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[1.0, float("-inf")], [3.0, 4.0]]])
    with pytest.raises(RuntimeError, match="-inf"):
        _op(op_name)(cost)


# ---------------------------------------------------------------------------
# Instances where +inf edges rule out a complete assignment.
#
# Contract: every op returns a maximum-cardinality matching over the allowed
# (finite) cells, minimum-cost among those, with every other row at -1. No op
# raises, and no op returns a pair whose input cost is +inf. Ties admit several
# optimal matchings, so the checks compare matched count and matched cost
# against a scipy reference instead of pinning specific columns.
# ---------------------------------------------------------------------------

_INF = float("inf")
# Penalty for the scipy reference. Independent of the ops' sentinel and far
# above any sum of the test costs (|cost| <= 3, K <= 40), so the reference
# optimum maximizes the number of allowed matches before minimizing cost.
_REF_PENALTY = 1e6

_SHAPES = [(2, 2), (5, 5), (8, 8), (9, 9), (8, 9), (9, 8), (4, 12), (12, 4), (40, 40)]
_SQUARE_SHAPES = [s for s in _SHAPES if s[0] == s[1]]
_DENSITIES = [0.3, 0.7, 0.95]


def _random_gated(
    shape: tuple[int, ...],
    forbid: float,
    *,
    negative: bool,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    cost = torch.rand(shape, generator=g, dtype=torch.float64) * 3.0
    if negative:
        cost = cost - 3.0
    gate = torch.rand(shape, generator=g) < forbid
    return cost.masked_fill(gate, _INF).to(dtype)


def _reference(cost: torch.Tensor) -> tuple[int, float]:
    """Max allowed-match count and its min cost, via scipy."""
    import scipy.optimize as sp

    c = cost.double().numpy()
    finite = torch.isfinite(cost).numpy()
    r, col = sp.linear_sum_assignment(
        torch.where(torch.isfinite(cost.double()), cost.double(), _REF_PENALTY).numpy()
    )
    keep = finite[r, col]
    return int(keep.sum()), float(c[r[keep], col[keep]].sum())


# Ops that solve in float32 whatever the input dtype.
_FLOAT32_INTERNAL = {"munkres", "hybrid", "jonker_dense_batch_cuda"}


def _check_row_to_col(
    cost: torch.Tensor, row_to_col: torch.Tensor, *, f32_internal: bool = False
) -> None:
    cost = cost.cpu()
    out = row_to_col.cpu()
    n, m = cost.shape
    assert out.shape == (n,)
    assert out.dtype == torch.int64
    rows = torch.nonzero(out >= 0).flatten()
    cols = out[rows]
    assert bool(((out >= -1) & (out < m)).all()), out.tolist()
    assert cols.unique().numel() == cols.numel(), f"column reused: {out.tolist()}"
    picked = cost[rows, cols]
    assert bool(torch.isfinite(picked).all()), f"forbidden pair matched: {out.tolist()}"
    ref_count, ref_cost = _reference(cost)
    assert rows.numel() == ref_count, (out.tolist(), ref_count)
    got = float(picked.double().sum())
    tol = 1e-3 if f32_internal or cost.dtype == torch.float32 else 1e-9
    assert got == pytest.approx(ref_cost, rel=tol, abs=tol), (got, ref_cost)


def _cases_2d(shapes):
    return [
        pytest.param(
            shape,
            forbid,
            negative,
            id=f"{shape[0]}x{shape[1]}-{forbid}-{'neg' if negative else 'pos'}",
        )
        for shape in shapes
        for forbid in _DENSITIES
        for negative in (False, True)
    ]


_ISSUE_CASES = {
    "2x2-col1-forbidden": torch.tensor([[0.1, _INF], [0.2, _INF]]),
    "all-inf-3x3": torch.full((3, 3), _INF),
    "all-inf-3x5": torch.full((3, 5), _INF),
    "neg-feasible-3x3": torch.tensor(
        [[-10.0, _INF, -10.0], [_INF, -10.0, -10.0], [-10.0, -10.0, _INF]]
    ),
}
for _n in (8, 9, 12):
    _m = torch.full((_n, _n), _INF)
    _m[:, 0] = 0.1
    _ISSUE_CASES[f"{_n}x{_n}-only-col0"] = _m


def _cpu_2d_names():
    return [name for name, *_ in CPU_2D_OPS]


def _2d_cases():
    # (op_name, device): every CPU op, and every CUDA op on a GPU.
    return [pytest.param(name, "cpu", id=f"{name}-cpu") for name, *_ in CPU_2D_OPS] + [
        pytest.param(name, "cuda", id=f"{name}-cuda", marks=pytest.mark.gpu)
        for name, *_ in CUDA_2D_OPS
    ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", list(_ISSUE_CASES))
@pytest.mark.parametrize(("op_name", "device"), _2d_cases())
def test_2d_infeasible_issue_cases(op_name, device, case, dtype):
    cost = _ISSUE_CASES[case].to(dtype)
    _check_row_to_col(
        cost,
        _op(op_name)(cost.to(device)),
        f32_internal=op_name in _FLOAT32_INTERNAL,
    )


def test_2x2_column_forbidden_leaves_one_row_unmatched():
    cost = _ISSUE_CASES["2x2-col1-forbidden"]
    for op_name in _cpu_2d_names():
        assert sorted(_op(op_name)(cost).tolist()) == [-1, 0], op_name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("shape", "forbid", "negative"), _cases_2d(_SHAPES))
@pytest.mark.parametrize(("op_name", "device"), _2d_cases())
def test_2d_random_gated_matches_reference(
    op_name, device, shape, forbid, negative, dtype
):
    cost = _random_gated(
        shape,
        forbid,
        negative=negative,
        dtype=dtype,
        seed=hash((shape, forbid, negative)) % 2**31,
    )
    _check_row_to_col(
        cost,
        _op(op_name)(cost.to(device)),
        f32_internal=op_name in _FLOAT32_INTERNAL,
    )


def _random_batch(shape, *, dtype, seed):
    problems = [
        _random_gated(shape, forbid, negative=negative, dtype=dtype, seed=seed + i)
        for i, (forbid, negative) in enumerate(
            (f, neg) for f in _DENSITIES for neg in (False, True)
        )
    ]
    return torch.stack(problems)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("op_name", [name for name, *_ in CPU_3D_OPS])
def test_3d_random_gated_matches_reference(op_name, shape, dtype):
    costs = _random_batch(shape, dtype=dtype, seed=7)
    out = _op(op_name)(costs)
    assert out.shape == costs.shape[:2]
    for b in range(costs.size(0)):
        _check_row_to_col(costs[b], out[b])


@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("op_name", [name for name, *_ in CPU_3D_UNPACKED_OPS])
def test_3d_unpacked_random_gated_matches_reference(op_name, shape):
    costs = _random_batch(shape, dtype=torch.float64, seed=11)
    matches, unmatched_rows, unmatched_cols, n_matched = _op(op_name)(costs)
    n, m = shape
    for b in range(costs.size(0)):
        k = int(n_matched[b])
        row_to_col = torch.full((n,), -1, dtype=torch.int64)
        pairs = matches[b, :k]
        row_to_col[pairs[:, 0]] = pairs[:, 1]
        _check_row_to_col(costs[b], row_to_col)
        assert sorted(unmatched_rows[b, : n - k].tolist()) == sorted(
            set(range(n)) - set(pairs[:, 0].tolist())
        )
        assert sorted(unmatched_cols[b, : m - k].tolist()) == sorted(
            set(range(m)) - set(pairs[:, 1].tolist())
        )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_cuda_batch_random_gated_matches_reference(shape, dtype):
    costs = _random_batch(shape, dtype=dtype, seed=13)
    out = _op("jonker_dense_batch")(costs.cuda())
    for b in range(costs.size(0)):
        _check_row_to_col(costs[b], out[b])


@pytest.mark.parametrize("op_name", [name for name, *_ in CPU_3D_OPS])
def test_3d_sentinel_is_per_problem(op_name):
    # Each problem's range alone keeps its float32 sentinel finite; the
    # range of the whole batch would not. One sentinel per problem solves
    # the batch, and each problem as it would be solved alone.
    costs = torch.tensor(
        [[[-1e38, _INF], [0.0, 0.0]], [[1e38, _INF], [0.0, 0.0]]],
        dtype=torch.float32,
    )
    out = _op(op_name)(costs)
    for b in range(costs.size(0)):
        assert torch.equal(out[b], _op("jonker_dense")(costs[b]))


@pytest.mark.parametrize(
    ("shape", "expected_op"),
    [((8, 8), "jonker_dense"), ((9, 9), "jonker_dense"), ((8, 9), "jonker_dense")],
)
@pytest.mark.parametrize("case", ["only-col0", "random"])
def test_solve_infeasible_shapes(shape, expected_op, case):
    from torchmatch.assignment import resolve_backend, solve

    if case == "only-col0":
        cost = torch.full(shape, _INF)
        cost[:, 0] = 0.1
    else:
        cost = _random_gated(shape, 0.8, negative=True, dtype=torch.float32, seed=3)
    assert resolve_backend(cost) == expected_op
    _check_row_to_col(cost, solve(cost))
    matches, unmatched_rows, unmatched_cols = solve(cost, unpack=True)
    assert bool(torch.isfinite(cost[matches[:, 0], matches[:, 1]]).all())
    n, m = shape
    assert sorted(unmatched_rows.tolist()) == sorted(
        set(range(n)) - set(matches[:, 0].tolist())
    )
    assert sorted(unmatched_cols.tolist()) == sorted(
        set(range(m)) - set(matches[:, 1].tolist())
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_unpack_packed_keeps_column_zero_matched(device):
    # Unmatched (-1) rows must not clear the mark of a matched column 0.
    from torchmatch.assignment._solve import _unpack_packed

    packed = torch.tensor([0, -1, -1, -1], device=device)
    matches, unmatched_rows, unmatched_cols = _unpack_packed(packed, 4)
    assert matches.cpu().tolist() == [[0, 0]]
    assert unmatched_rows.cpu().tolist() == [1, 2, 3]
    assert unmatched_cols.cpu().tolist() == [1, 2, 3]


@pytest.mark.parametrize("op_name", ["jonker_dense"])
def test_sentinel_overflow_rejected(op_name):
    # (K + 1) * range = 3 * 2e38 exceeds the float32 maximum.
    cost = torch.tensor([[-2e38, _INF], [0.0, 0.0]], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="sentinel"):
        _op(op_name)(cost)


def test_solve_3d_infeasible():
    from torchmatch.assignment import solve

    costs = _random_batch((9, 9), dtype=torch.float32, seed=17)
    out = solve(costs)
    for b in range(costs.size(0)):
        _check_row_to_col(costs[b], out[b])
    matches, _ur, _uc, n_matched = solve(costs, unpack=True)
    for b in range(costs.size(0)):
        pairs = matches[b, : int(n_matched[b])]
        assert bool(torch.isfinite(costs[b][pairs[:, 0], pairs[:, 1]]).all())


@pytest.mark.parametrize("op_name", ["jonker_dense"])
def test_input_not_mutated_by_inf_rewrite(op_name):
    cost = torch.tensor([[1.0, _INF], [_INF, _INF]], dtype=torch.float64)
    before = cost.clone()
    _op(op_name)(cost)
    assert torch.equal(cost, before)


@pytest.mark.parametrize("op_name", _cpu_2d_names())
def test_non_contiguous_input(op_name):
    base = _random_gated((9, 7), 0.5, negative=True, dtype=torch.float64, seed=5)
    cost = base.t()  # (7, 9), non-contiguous view
    assert not cost.is_contiguous()
    _check_row_to_col(cost, _op(op_name)(cost))
