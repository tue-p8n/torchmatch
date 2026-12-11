"""
Direct access to ``torch.ops.assignment.*`` ops.

Each attribute is the corresponding op handle, so callers that want to
pin a specific backend (e.g. for benchmarking or to sidestep the
dispatcher's AUTO branch) write::

    from torchmatch.assignment.ops import jonker_dense

    result = jonker_dense(cost)
"""

from __future__ import annotations

import torch

_OPS = torch.ops.assignment

jonker_dense = _OPS.jonker_dense
jonker_dense_batch = _OPS.jonker_dense_batch
jonker_dense_batch_unpacked = _OPS.jonker_dense_batch_unpacked

greedy = _OPS.greedy

# CUDA-only persistent Triton solvers.
munkres = _OPS.munkres
lawler = _OPS.lawler
hybrid = _OPS.hybrid

__all__ = [
    "greedy",
    "hybrid",
    "jonker_dense",
    "jonker_dense_batch",
    "jonker_dense_batch_unpacked",
    "lawler",
    "munkres",
]
