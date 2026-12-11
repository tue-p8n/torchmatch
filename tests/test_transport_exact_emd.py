"""Correctness tests for transport.matrix exact_emd."""

from __future__ import annotations

import pytest
import torch
from torchmatch.transport.matrix import Backend, solve


def test_exact_emd_returns_plan_shape():
    cost = torch.rand(2, 3, 4, dtype=torch.float64)
    plan = solve(cost, backend=Backend.EXACT_EMD)
    assert plan.shape == (2, 3, 4)


def test_exact_emd_plan_satisfies_marginals():
    torch.manual_seed(0)
    cost = torch.rand(4, 4, dtype=torch.float64)
    plan = solve(cost, backend=Backend.EXACT_EMD)
    a_uniform = torch.full((4,), 0.25, dtype=torch.float64)
    b_uniform = torch.full((4,), 0.25, dtype=torch.float64)
    assert torch.allclose(plan.sum(dim=1), a_uniform, atol=1e-6)
    assert torch.allclose(plan.sum(dim=0), b_uniform, atol=1e-6)


def test_exact_emd_low_eps_log_sinkhorn_approaches_exact():
    # Convergence sanity: small eps log_sinkhorn ~ exact_emd on small problem.
    torch.manual_seed(0)
    cost = torch.rand(4, 4, dtype=torch.float64)
    exact = solve(cost, backend=Backend.EXACT_EMD)
    log_plan = solve(cost, backend=Backend.LOG_SINKHORN, reg=1e-3, n_iter=500)
    sinkhorn_plan = log_plan.exp()
    assert torch.allclose(sinkhorn_plan, exact, atol=1e-2)


def test_exact_emd_rejects_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the negative test")
    cost = torch.rand(2, 3, 3, dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="EXACT_EMD is CPU-only"):
        solve(cost, backend=Backend.EXACT_EMD)


def test_exact_emd_rejects_inf_cost():
    cost = torch.rand(2, 3, 3, dtype=torch.float64)
    cost[0, 1, 2] = float("inf")
    with pytest.raises(ValueError, match=r"does not support \+inf"):
        solve(cost, backend=Backend.EXACT_EMD)


def test_exact_emd_rejects_mask():
    # mask is fused into cost as +inf before dispatch; EXACT_EMD then
    # rejects the +inf entries with the same clear error.
    cost = torch.rand(2, 3, 3, dtype=torch.float64)
    mask = torch.ones(2, 3, 3, dtype=torch.bool)
    mask[0, 1, 2] = False
    with pytest.raises(ValueError, match=r"does not support \+inf"):
        solve(cost, backend=Backend.EXACT_EMD, mask=mask)


@pytest.mark.parametrize(
    ("n", "m", "kind"),
    [
        (1, 1, "uniform"),
        (3, 7, "uniform"),
        (7, 3, "uniform"),
        (16, 16, "uniform"),
        (12, 12, "tied"),
        (8, 10, "negative"),
        (10, 10, "sparse_marginals"),
    ],
)
def test_exact_emd_matches_linear_program_optimum(n, m, kind):
    import numpy as np
    from scipy.optimize import linprog

    g = torch.Generator().manual_seed(17 + n * 31 + m)
    if kind == "tied":
        cost = torch.randint(0, 4, (n, m), generator=g).double()
    elif kind == "negative":
        cost = torch.rand(n, m, generator=g, dtype=torch.float64) * 20.0 - 10.0
    else:
        cost = torch.rand(n, m, generator=g, dtype=torch.float64)

    a = torch.rand(n, generator=g, dtype=torch.float64) + 0.1
    b = torch.rand(m, generator=g, dtype=torch.float64) + 0.1
    if kind == "sparse_marginals":
        a[0] = 0.0
        a[n // 2] = 0.0
        b[1] = 0.0
        b[-1] = 0.0
    a = a / a.sum()
    b = b / b.sum()

    plan = solve(cost, a=a, b=b, backend=Backend.EXACT_EMD)
    assert (plan >= -1e-12).all()
    assert torch.allclose(plan.sum(dim=1), a, atol=1e-9)
    assert torch.allclose(plan.sum(dim=0), b, atol=1e-9)

    # Verify optimal objective against SciPy's HiGHS LP solver.
    a_eq = np.zeros((n + m, n * m), dtype=np.float64)
    for i in range(n):
        a_eq[i, i * m : (i + 1) * m] = 1.0
    for j in range(m):
        a_eq[n + j, j::m] = 1.0
    b_eq = np.concatenate([a.numpy(), b.numpy()])
    res = linprog(cost.numpy().ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0, None))
    assert res.success
    got_cost = float((plan * cost).sum())
    assert got_cost == pytest.approx(float(res.fun), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(("n", "m"), [(6, 8), (3, 7), (7, 3)])
def test_exact_emd_float32_rectangular_uniform_marginals(n, m):
    import numpy as np
    from scipy.optimize import linprog

    g = torch.Generator().manual_seed(42 + n * 17 + m)
    cost = torch.rand(n, m, generator=g, dtype=torch.float32)

    plan = solve(cost, backend=Backend.EXACT_EMD)
    assert plan.shape == (n, m)
    assert plan.dtype == torch.float32
    assert (plan >= -1e-6).all()

    a_uniform = torch.full((n,), 1.0 / n, dtype=torch.float32)
    b_uniform = torch.full((m,), 1.0 / m, dtype=torch.float32)
    assert torch.allclose(plan.sum(dim=1), a_uniform, atol=1e-5)
    assert torch.allclose(plan.sum(dim=0), b_uniform, atol=1e-5)

    a_eq = np.zeros((n + m, n * m), dtype=np.float64)
    for i in range(n):
        a_eq[i, i * m : (i + 1) * m] = 1.0
    for j in range(m):
        a_eq[n + j, j::m] = 1.0
    b_eq = np.concatenate([a_uniform.double().numpy(), b_uniform.double().numpy()])
    res = linprog(cost.double().numpy().ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0, None))
    assert res.success
    got_cost = float((plan.double() * cost.double()).sum())
    assert got_cost == pytest.approx(float(res.fun), rel=1e-5, abs=1e-5)


def test_exact_emd_rejects_unbalanced_marginals():
    cost = torch.rand(4, 4, dtype=torch.float64)
    a = torch.full((4,), 0.25, dtype=torch.float64)
    b = torch.full((4,), 0.125, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        solve(cost, a=a, b=b, backend=Backend.EXACT_EMD)
