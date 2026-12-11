---
title: Quickstart
description: Install torchmatch and run your first assignment and transport ops.
navigation:
  title: Quickstart
  icon: i-lucide-rocket
---

torchmatch is a PyTorch extension providing two families of solvers:

- **[Assignment](/resources/assignment)** — the linear assignment problem (LAP): one-to-one matching
  that minimises total cost. Used in tracking-by-detection (assigning detector outputs to
  object tracks across frames), DETR-style set losses (matching model predictions to
  ground-truth targets before computing a training loss), and cluster evaluation (measuring
  how well predicted clusters align with ground-truth labels).
- **[Transport](/resources/transport)** — optimal transport: computing the minimum-cost way to
  transform one probability distribution into another. Used for comparing point clouds,
  learning geometry-aware losses, and aligning feature distributions across datasets
  (domain adaptation).

Both problem families (assignment and transport) are registered as `torch.ops.*` custom ops
(meaning they work natively with `torch.compile` and the rest of the PyTorch ecosystem).

## Installation

```bash
pip install torchmatch
```

That is the only install path.
PyPI carries one stable-ABI wheel (`cp312-abi3`) per platform,
Linux (x86-64) and Windows (x86-64),
for every machine, CPU-only or with a GPU,
plus a source distribution (`sdist`).
On a platform without a matching wheel,
pip installs the sdist,
and `import torchmatch` compiles the C++ CPU kernels on first import
and caches the result.
No install step compiles CUDA code:
the GPU solvers are Triton kernels, compiled at their first use.

Triton is not a declared dependency.
PyTorch's Linux CUDA wheels already install a matching Triton;
elsewhere, `pip install triton` (a version that matches your PyTorch) adds it.
Without Triton, GPU assignment solves fall back to a CPU round trip,
or to the pure-PyTorch solver when `same_device=True`,
with a one-time warning.

Upgrading from 1.x?
Custom `--extra-index-url` package indexes are no longer used;
a plain `pip install torchmatch` installs the stable-ABI wheel.
See [Migrating from 1.x](/quickstart/migrating).

Requirements:

| | Required | Notes |
|---|---|---|
| Python | ≥ 3.12 | The `cp312-abi3` wheel serves every Python version from 3.12 on |
| PyTorch | ≥ 2.11 | Any build: CPU or CUDA |
| CPU | x86-64 with AVX2/FMA | Other CPUs install the sdist, which compiles on first import (see above) |
| CUDA | optional | GPU solvers and `samples.loss` need a CUDA device and Triton |

## Importing

`import torchmatch` immediately loads both the assignment and transport sub-packages (no
separate import needed for each):

```python
import torch
import torchmatch

# Assignment: ready immediately
row_to_col = torchmatch.assignment.solve(torch.rand(8, 8))

# Transport matrix face: ready immediately
log_plan = torchmatch.transport.matrix.solve(torch.rand(8, 12))

# Transport samples face: CUDA required
x = torch.randn(512, 3, device='cuda')
y = torch.randn(512, 3, device='cuda')
loss = torchmatch.transport.samples.loss(x, y)
```

## First assignment

Solve a single 3 × 3 cost matrix:

```python
import torch
import torchmatch

cost = torch.tensor([
    [4.0, 1.0, 3.0],
    [2.0, 0.0, 5.0],
    [3.0, 2.0, 2.0],
])
row_to_col = torchmatch.assignment.solve(cost)      # [1, 0, 2]
print(cost[torch.arange(3), row_to_col].sum())      # 5.0, the optimum
```

Unmatched rows (rectangular input, N > M) return `−1`:

```python
cost = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
print(torchmatch.assignment.solve(cost).tolist())   # [0, 1, -1]
```

See the [Assignment quickstart](/quickstart/resources/assignment) for batched problems, unpacking, and
direct op access.

## First transport solve

Compute a transport plan between two distributions represented as a cost matrix
(entropy-regularised, which makes the problem smooth and differentiable):

The result is returned in log space for numerical stability; call `.exp()` to recover the
actual transport plan.

```python
import torch
import torchmatch

cost = torch.rand(8, 12)                            # (source, target) cost
log_plan = torchmatch.transport.matrix.solve(cost)  # (8, 12) in log space
plan = log_plan.exp()
plan.backward(torch.ones_like(plan))               # differentiable
```

Compute an optimal-transport loss (Wasserstein distance) between two point clouds — a scalar
measuring how far apart the two sets of points are as distributions (CUDA required):

```python
x = torch.randn(512, 3, device='cuda', requires_grad=True)
y = torch.randn(512, 3, device='cuda')
loss = torchmatch.transport.samples.loss(x, y)
loss.backward()
```

See the [Transport quickstart](/quickstart/resources/transport) for regularisation strength, debiasing
(a correction that removes entropy artifacts from the plan), and backend selection.

## Op namespaces

Every op binds at two locations:

```python
# Python-friendly (autocomplete, type-checks)
a = torch.full((1, cost.size(0)), 1.0 / cost.size(0))
b = torch.full((1, cost.size(1)), 1.0 / cost.size(1))
torchmatch.assignment.ops.jonker_dense(cost)
torchmatch.transport.matrix.ops.log_sinkhorn(cost.unsqueeze(0), 0.1, 100, a, b, None, None)

# torch.ops namespace (inside torch.compile, dynamic dispatch)
torch.ops.assignment.jonker_dense(cost)
torch.ops.transport.log_sinkhorn(cost.unsqueeze(0), 0.1, 100, a, b, None, None)
```

Both forms are identical objects: `torchmatch.assignment.ops.jonker_dense is torch.ops.assignment.jonker_dense` is `True`.

## Development environment (Nix)

The repo ships a self-contained `flake.nix`:

```bash
nix develop                   # default = cu128
nix develop .#cpu             # CPU-only
nix develop .#cu126 / .#cu128 / .#cu130 / .#cu132 / .#cu134
```

Inside the shell: `uv sync --extra cu128 --all-groups` then `just test`.

## Next steps

**Assignment**
- [Quickstart](/quickstart/resources/assignment): batched problems, unpacking, backends
- [Tracking tutorial](/resources/assignment/tracking): end-to-end SORT-style tracking
- [Algorithms](/resources/assignment/algorithms): JV, Munkres, Lawler, Hybrid derivations
- [Reference](/resources/assignment/reference): op signatures and constraints
- [Choosing](/resources/assignment/choosing): decision trees for CPU and GPU costs
- [Migrating from 1.x](/quickstart/migrating): what changed in 2.0

**Transport**
- [Quickstart](/quickstart/resources/transport): `matrix.solve` and `samples.loss`
- [Point-cloud tutorial](/resources/transport/point-clouds): Wasserstein training loss
- [Algorithms](/resources/transport/algorithms): Sinkhorn, debiasing, unbalanced OT
- [Reference](/resources/transport/reference): `matrix.solve` and `samples.loss` signatures
- [Choosing](/resources/transport/choosing): backend selection guide
