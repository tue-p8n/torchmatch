"""pytest-benchmark suite: single-problem ops by distribution, N, dtype, device."""

from __future__ import annotations

import pytest
import torch
from _costgen import DISTRIBUTIONS, generate
from _triton_guard import triton_kernel_compiles

pytestmark = pytest.mark.timeout(0)

# The GPU solvers are Triton kernels: they need a GPU on which Triton runs.
_CUDA_SKIP = pytest.mark.skipif(
    not triton_kernel_compiles(), reason="needs a CUDA device with a working Triton"
)

_DTYPES = [torch.float32, torch.float64]
_DTYPE_IDS = ["f32", "f64"]
_SIZES = [16, 64, 256, 1024]
_CPU_OPS = ["jonker_dense"]
# jonker_dense is the Triton JV solver on a CUDA tensor.
_CUDA_OPS = ["jonker_dense", "munkres", "lawler", "hybrid"]


@pytest.mark.benchmark(group="single-cpu")
@pytest.mark.parametrize("op_name", _CPU_OPS)
@pytest.mark.parametrize("n", _SIZES)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_single_cpu(benchmark, dist, dtype, n, op_name):
    cost = generate(dist, n, dtype, "cpu")
    op = getattr(torch.ops.assignment, op_name)
    benchmark(op, cost)


@_CUDA_SKIP
@pytest.mark.benchmark(group="single-cuda")
@pytest.mark.parametrize("op_name", _CUDA_OPS)
@pytest.mark.parametrize("n", _SIZES)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_single_cuda(benchmark, dist, dtype, n, op_name):
    cost = generate(dist, n, dtype, "cuda")
    op = getattr(torch.ops.assignment, op_name)

    def _run():
        out = op(cost)
        torch.cuda.synchronize()
        return out

    # One untimed call compiles the kernels and builds the solver workspace.
    _run()
    benchmark(_run)
