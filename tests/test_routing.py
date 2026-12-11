"""Routing of ``solve()``: the routing table, and its wiring, on CPU tensors only.

The table is :func:`torchmatch.assignment._solve.route`, a pure function of
the device type, the shape, ``same_device``, the tracing and capture state,
and whether Triton can run, so every row is checked here without a GPU. The
wiring tests drive ``solve()`` and the CUDA kernels of the registered ops
through each route with recording stubs.
"""

from __future__ import annotations

import contextlib
import types

import pytest
import torch
from torchmatch.assignment import _gpu, resolve_backend, solve
from torchmatch.assignment import _solve as solve_mod

route = solve_mod.route


def _gpu_route(
    shape, *, same_device=False, tracing=False, capturing=False, triton=True
):
    return route(
        "cuda",
        shape,
        same_device=same_device,
        tracing=tracing,
        capturing=capturing,
        triton=triton,
    )


@pytest.mark.parametrize("shape", [(4, 4), (300, 900), (2, 8, 8), (128, 8, 12)])
@pytest.mark.parametrize("same_device", [False, True])
def test_cpu_cost_always_solves_on_cpu(shape, same_device):
    for tracing in (False, True):
        where = route(
            "cpu",
            shape,
            same_device=same_device,
            tracing=tracing,
            capturing=False,
            triton=True,
        )
        assert where == "cpu"


@pytest.mark.parametrize("shape", [(8, 8), (256, 256), (300, 900), (2, 8, 8)])
def test_mps_cost_routes_to_round_trip_or_torch(shape):
    assert (
        route(
            "mps",
            shape,
            same_device=False,
            tracing=False,
            capturing=False,
            triton=False,
        )
        == "round_trip"
    )
    assert (
        route(
            "mps",
            shape,
            same_device=True,
            tracing=False,
            capturing=False,
            triton=False,
        )
        == "torch"
    )
    assert (
        route(
            "mps",
            shape,
            same_device=False,
            tracing=True,
            capturing=False,
            triton=False,
        )
        == "torch"
    )


@pytest.mark.parametrize("shape", [(8, 8), (256, 256), (300, 900), (2, 8, 8)])
def test_tracing_or_capture_uses_triton_on_device(shape):
    assert _gpu_route(shape, tracing=True) == "triton"
    assert _gpu_route(shape, capturing=True) == "triton"
    assert _gpu_route(shape, tracing=True, same_device=True) == "triton"


def test_tracing_without_triton_uses_torch():
    assert _gpu_route((8, 8), tracing=True, triton=False) == "torch"


def test_capture_without_triton_is_an_error():
    assert _gpu_route((8, 8), capturing=True, triton=False) == "capture_error"


@pytest.mark.parametrize("shape", [(8, 8), (256, 256), (2, 8, 8)])
def test_same_device_uses_triton_or_torch(shape):
    assert _gpu_route(shape, same_device=True) == "triton"
    assert _gpu_route(shape, same_device=True, triton=False) == "torch"


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((128, 512), "triton"),  # wide (M >= 2N), 65536 cells
        ((100, 1000), "triton"),  # wide, above the cell threshold
        ((127, 512), "round_trip"),  # wide, below the cell threshold
        ((256, 256), "round_trip"),  # square
        ((200, 399), "round_trip"),  # not wide enough
        ((1000, 100), "round_trip"),  # tall
        ((8, 8), "round_trip"),
    ],
)
def test_single_problem_thresholds(shape, expected):
    assert _gpu_route(shape) == expected


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((64, 32, 32), "triton"),  # 64 problems of 1024 cells
        ((65, 40, 40), "triton"),
        ((63, 32, 32), "round_trip"),  # too few problems
        ((64, 31, 31), "round_trip"),  # too small problems
        ((2, 8, 12), "triton"),  # rectangular, any size
        ((1, 12, 8), "triton"),
        ((2, 8, 8), "round_trip"),
    ],
)
def test_batch_thresholds(shape, expected):
    assert _gpu_route(shape) == expected


@pytest.mark.parametrize("shape", [(128, 512), (64, 32, 32), (2, 8, 12), (8, 8)])
def test_no_triton_round_trips(shape):
    assert _gpu_route(shape, triton=False) == "round_trip"


def test_thresholds_default_values():
    assert solve_mod.TRITON_MIN_CELLS == 65536
    assert solve_mod.TRITON_MIN_ASPECT == 2
    assert solve_mod.TRITON_MIN_BATCH == 64
    assert solve_mod.TRITON_MIN_BATCH_CELLS == 1024


def test_thresholds_read_from_environment(monkeypatch):
    import importlib.util

    monkeypatch.setenv("TORCHMATCH_TRITON_MIN_CELLS", "16")
    monkeypatch.setenv("TORCHMATCH_TRITON_MIN_ASPECT", "1")
    monkeypatch.setenv("TORCHMATCH_TRITON_MIN_BATCH", "2")
    monkeypatch.setenv("TORCHMATCH_TRITON_MIN_BATCH_CELLS", "4")
    spec = importlib.util.find_spec("torchmatch.assignment._solve")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)  # a separate copy; the package keeps its own
    kwargs = {"same_device": False, "tracing": False, "capturing": False}
    assert fresh.route("cuda", (4, 4), triton=True, **kwargs) == "triton"
    assert fresh.route("cuda", (2, 2, 2), triton=True, **kwargs) == "triton"


def test_invalid_threshold_warns_and_keeps_default(monkeypatch):
    monkeypatch.setenv("TORCHMATCH_TRITON_MIN_CELLS", "lots")
    with pytest.warns(UserWarning, match="TORCHMATCH_TRITON_MIN_CELLS"):
        value = solve_mod._env_number("TORCHMATCH_TRITON_MIN_CELLS", 65536)
    assert value == 65536


# --------------------------------------------------------------------- wiring


@pytest.fixture
def record(monkeypatch):
    """Recording stubs for every op ``solve()`` dispatches to."""
    calls: list[tuple[str, torch.Tensor, dict]] = []

    def _stub(name):
        def _fn(cost, **kwargs):
            calls.append((name, cost, kwargs))
            shape = cost.shape[:-1]
            return torch.zeros(shape, dtype=torch.long, device=cost.device)

        return _fn

    names = [
        "jonker_dense",
        "jonker_dense_batch",
        "jonker_dense_batch_unpacked",
        "munkres",
        "lawler",
        "hybrid",
        "greedy",
        "torch_batch",
    ]
    stubs = types.SimpleNamespace(**{name: _stub(name) for name in names})
    monkeypatch.setattr(solve_mod, "_OPS", stubs)
    return calls


def _force_route(monkeypatch, where):
    monkeypatch.setattr(solve_mod, "_jv_route", lambda *_a, **_k: where)


def test_triton_route_calls_jonker_dense_ops(monkeypatch, record):
    _force_route(monkeypatch, "triton")
    solve(torch.zeros(4, 6))
    solve(torch.zeros(3, 4, 6))
    assert [name for name, *_ in record] == ["jonker_dense", "jonker_dense_batch"]


def test_round_trip_route_solves_a_cpu_copy(monkeypatch, record):
    _force_route(monkeypatch, "round_trip")
    out = solve(torch.zeros(16, 16))
    name, cost, _ = record[-1]
    assert name == "jonker_dense"
    assert cost.device.type == "cpu"
    assert out.shape == (16,)


def test_torch_route_runs_eager_with_check(monkeypatch, record):
    _force_route(monkeypatch, "torch")
    out = solve(torch.zeros(4, 6))
    name, cost, kwargs = record[-1]
    assert name == "torch_batch"
    assert cost.shape == (1, 4, 6)
    assert kwargs == {"mode": "eager", "check": True}
    assert out.shape == (4,)


def test_torch_route_under_tracing_runs_loop_without_check(monkeypatch, record):
    _force_route(monkeypatch, "torch")
    monkeypatch.setattr(solve_mod, "skip_value_checks", lambda _cost: True)
    solve(torch.zeros(2, 4, 6))
    _, cost, kwargs = record[-1]
    assert cost.shape == (2, 4, 6)
    assert kwargs == {"mode": "loop", "check": False}


def test_capture_error_route_raises(monkeypatch, record):
    _force_route(monkeypatch, "capture_error")
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        solve(torch.zeros(4, 4))
    assert record == []


def test_backend_torch_calls_the_pytorch_solver(record):
    solve(torch.zeros(5, 7), backend="torch")
    assert record[-1][0] == "torch_batch"


def test_backend_torch_rejects_capture(monkeypatch, record):
    monkeypatch.setattr(solve_mod, "_context", lambda _cost: (False, True))
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        solve(torch.zeros(5, 7), backend="torch")
    assert record == []


@pytest.mark.parametrize("backend", ["munkres", "lawler", "hybrid"])
def test_primed_backends_are_never_automatic(record, backend):
    solve(torch.zeros(4, 4))
    assert all(name not in ("munkres", "lawler", "hybrid") for name, *_ in record)
    with pytest.raises(ValueError, match="needs a CUDA tensor"):
        solve(torch.zeros(4, 4), backend=backend)


def test_jv_route_uses_the_installed_package_under_tracing(monkeypatch):
    # A traced call must not import Triton: it routes on TRITON_INSTALLED.
    def _no_import():
        msg = "triton_jv() must not be called while tracing"
        raise AssertionError(msg)

    monkeypatch.setattr(_gpu, "triton_jv", _no_import)
    monkeypatch.setattr(_gpu, "TRITON_INSTALLED", True)
    monkeypatch.setattr(solve_mod, "skip_value_checks", lambda _cost: True)
    cost = torch.empty(4, 4, device="meta")
    assert solve_mod._jv_route(cost, same_device=False) == "triton"
    monkeypatch.setattr(_gpu, "TRITON_INSTALLED", False)
    assert solve_mod._jv_route(cost, same_device=False) == "torch"


def test_jv_route_imports_triton_in_eager_use(monkeypatch):
    monkeypatch.setattr(_gpu, "triton_jv", lambda: None)
    cost = torch.empty(128, 512, device="meta")
    assert solve_mod._jv_route(cost, same_device=False) == "round_trip"
    assert solve_mod._jv_route(cost, same_device=True) == "torch"
    monkeypatch.setattr(_gpu, "triton_jv", object)
    assert solve_mod._jv_route(cost, same_device=False) == "triton"


# ------------------------------------------- CUDA kernels of the registered ops


@pytest.fixture
def gpu_stubs(monkeypatch):
    """Run the CUDA kernels of the registered ops on CPU tensors, with stubs."""
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(_gpu, "_capturing", lambda: False)

    def _torch_batch(costs, **_kwargs):
        calls.append("torch")
        return torch.zeros(costs.shape[:2], dtype=torch.long)

    from torchmatch.assignment import _torch

    monkeypatch.setattr(_torch, "jonker_batch", _torch_batch)
    return calls


def test_jv_kernel_prefers_triton(monkeypatch, gpu_stubs):
    launched = []

    def _launch(costs):
        launched.append(costs.shape)
        return torch.zeros(costs.shape[:2], dtype=torch.long), None

    jv = types.SimpleNamespace(launch=_launch, check_flags=lambda _flags: None)
    monkeypatch.setattr(_gpu, "triton_jv", lambda: jv)
    _gpu._jonker_batch_cuda(torch.zeros(2, 3, 4))
    assert launched == [(2, 3, 4)]
    assert gpu_stubs == []


def test_jv_kernel_without_triton_uses_torch(monkeypatch, gpu_stubs):
    monkeypatch.setattr(_gpu, "triton_jv", lambda: None)
    _gpu._jonker_batch_cuda(torch.zeros(2, 3, 4))
    assert gpu_stubs == ["torch"]


def test_jv_kernel_under_capture_without_triton_raises(monkeypatch, gpu_stubs):
    monkeypatch.setattr(_gpu, "triton_jv", lambda: None)
    monkeypatch.setattr(_gpu, "_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        _gpu._jonker_batch_cuda(torch.zeros(2, 3, 4))
    assert gpu_stubs == []


@pytest.mark.parametrize("name", ["munkres", "lawler", "hybrid"])
def test_primed_solvers_use_triton_or_raise(monkeypatch, name):
    ran = []
    module = types.SimpleNamespace(**{name: lambda _cost: ran.append("triton")})
    monkeypatch.setattr(_gpu, "_persistent_module", lambda _name: module)
    _gpu.run_persistent(name, torch.zeros(3, 3))
    assert ran == ["triton"]
    monkeypatch.setattr(_gpu, "_persistent_module", lambda _name: None)
    with pytest.raises(RuntimeError, match="Triton cannot run"):
        _gpu.run_persistent(name, torch.zeros(3, 3))


def test_compile_detection_marks_a_call_as_traced(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    tracing, capturing = solve_mod._context(torch.zeros(2, 2))
    assert tracing
    assert not capturing


def test_resolve_backend_names(monkeypatch):
    assert resolve_backend(torch.zeros(16, 16)) == "jonker_dense"
    assert resolve_backend(torch.zeros(4, 8, 12)) == "jonker_dense_batch"
    assert resolve_backend(torch.zeros(4, 4), backend="hybrid") == "hybrid"
    for where, expected in [
        ("round_trip", "cpu:jonker_dense"),
        ("triton", "jonker_dense"),
        ("torch", "torch"),
    ]:
        _force_route(monkeypatch, where)
        assert resolve_backend(torch.zeros(16, 16)) == expected
    _force_route(monkeypatch, "capture_error")
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        resolve_backend(torch.zeros(16, 16))


def test_solve_compiles_fullgraph_on_cpu():
    cost = torch.rand(6, 9, dtype=torch.float64)
    compiled = torch.compile(solve, fullgraph=True, backend="eager")
    assert torch.equal(compiled(cost), solve(cost))
