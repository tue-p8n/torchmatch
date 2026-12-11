---
title: Linear assignment and optimal transport solvers
description: Linear assignment and optimal transport solvers for PyTorch on CPU and CUDA.
hero:
  variant: minimal
  lead: Linear assignment and optimal transport solvers for PyTorch tensors on CPU and CUDA, supporting single matrices, batches, and raw point clouds.
  links:
    - label: Quickstart
      to: /quickstart
      trailingIcon: i-lucide-arrow-right
    - label: Docs
      to: /api/torchmatch
      color: neutral
      variant: outline
    - label: GitHub
      to: https://github.com/tue-p8n/torchmatch
      target: _blank
      icon: i-simple-icons-github
      color: neutral
      variant: ghost
---

```bash
pip install torchmatch
```

::::div{.tm-family-block}

## Assignment

Solve linear assignment on 2-D and batched 3-D cost matrices, pairing each row with at most one column at minimum total cost.

:::div{.tm-actions}
:u-button{label="Quickstart" to="/quickstart/assignment" size="sm" trailing-icon="i-lucide-arrow-right"}
:u-button{label="Guides" to="/resources/assignment" size="sm" color="neutral" variant="outline"}
:u-button{label="Notebooks" to="/resources/tutorials" size="sm" color="neutral" variant="outline"}
:u-button{label="Docs" to="/api/torchmatch/assignment" size="sm" color="neutral" variant="outline"}
:::

::algorithm-list
---
items:
  - name: Jonker–Volgenant
    device: CPU · CUDA
    description: Default exact solver for square and rectangular matrices, single or batched.
  - name: Munkres
    device: CUDA
    description: Classical Hungarian solver.
  - name: Lawler
    device: CUDA
    description: Tree-based Hungarian solver in double precision.
  - name: Hybrid
    device: CUDA
    description: Switches between classical and tree-based steps per iteration.
  - name: Greedy
    device: CPU · CUDA
    description: Single-pass approximate solver.
---
::

:::div{.tm-use-cases}

::div{.tm-use-case}
### Multi-object tracking (SORT, ByteTrack)

Stack per-frame track-to-detection cost matrices into a `(B, N_tracks, M_dets)` batch and pass `unpack=True` to get matched pairs and unmatched indices in one call.

```python
import torchmatch

matches, unmatched_tracks, unmatched_dets, n_matched = (
    torchmatch.assignment.solve(costs, unpack=True)
)
```
::

::div{.tm-use-case}
### Set-prediction losses (DETR, Mask2Former)

Batch per-image prediction-to-target cost matrices with `+inf` in padded columns and call `assignment.solve`. Unmatched rows return `-1`.

```python
import torchmatch

matches = torchmatch.assignment.solve(costs)
```
::

::div{.tm-use-case}
### Drop-in replacement for SciPy

`assignment.solve` returns the same optimal assignment as `scipy.optimize.linear_sum_assignment` on square and rectangular tensors without converting to NumPy.

```python
import torch
import torchmatch

row_to_col = torchmatch.assignment.solve(cost)
matched = row_to_col >= 0
total = cost[torch.arange(cost.size(0))[matched], row_to_col[matched]].sum()
```
::

:::

::::

::::div{.tm-family-block}

## Optimal transport

Optimal transport plans and Wasserstein distances between weighted sets and point clouds, with gradients through the inputs.

:::div{.tm-actions}
:u-button{label="Quickstart" to="/quickstart/transport" size="sm" trailing-icon="i-lucide-arrow-right"}
:u-button{label="Guides" to="/resources/transport" size="sm" color="neutral" variant="outline"}
:u-button{label="Notebooks" to="/resources/tutorials" size="sm" color="neutral" variant="outline"}
:u-button{label="Docs" to="/api/torchmatch/transport" size="sm" color="neutral" variant="outline"}
:::

::algorithm-list
---
items:
  - name: Log-domain Sinkhorn
    device: CPU · CUDA
    description: Differentiable transport plan computed in log space.
  - name: Sinkhorn divergence
    device: CPU · CUDA
    description: Debiased distance that equals zero for identical distributions.
  - name: Unbalanced Sinkhorn
    device: CPU · CUDA
    description: Relaxes mass constraints for noisy inputs, outliers, or unequal weights.
  - name: Exact EMD
    device: CPU
    description: Unregularized optimal transport via network simplex.
  - name: Point-cloud loss
    device: CUDA
    description: Sinkhorn distance on raw point clouds without forming an N by M matrix.
---
::

:::div{.tm-use-cases}

::div{.tm-use-case}
### Point-cloud Wasserstein loss

Compute the Sinkhorn distance directly on raw CUDA point clouds without allocating the full pairwise distance matrix.

```python
import torchmatch

loss = torchmatch.transport.samples.loss(pred, target, debias=True)
loss.backward()
```
::

::div{.tm-use-case}
### Differentiable soft matching

Return a smooth transport plan in log space so gradients flow back through the cost matrix. Smaller values of `reg` produce sharper matches.

```python
import torch
import torchmatch

log_plan = torchmatch.transport.matrix.solve(cost, reg=0.05)
loss = (log_plan.exp() * cost).sum(-1).mean()
loss.backward()
```
::

::div{.tm-use-case}
### Outliers and partial matching

Pass `backend="unbalanced_sinkhorn"` when sets contain outliers or unequal total mass. Smaller values of `rho` allow more mass to go unmatched.

```python
import torchmatch

log_plan = torchmatch.transport.matrix.solve(
    cost,
    backend="unbalanced_sinkhorn",
    rho=0.5,
)
```
::

:::

::::

::::div{.tm-family-block}

## Explore the documentation

:::div{.tm-actions}
:u-button{label="Quickstart" to="/quickstart" trailing-icon="i-lucide-arrow-right"}
:u-button{label="Resources & Notebooks" to="/resources" color="neutral" variant="outline"}
:u-button{label="Docs" to="/api/torchmatch" color="neutral" variant="outline"}
:::

::::
