"""
Cost-matrix optimal-transport solvers.

Takes a (B, N, M) cost matrix and returns a transport plan (or scalar
divergence). The dispatcher pattern mirrors :mod:`torchmatch.assignment`.
"""

from __future__ import annotations

from torchmatch.transport.matrix._cpu import load_cpu

# Populate torch.ops.transport.* before ops.py and _solve.py import-time
# bind to it. Mirrors the load order in torchmatch.assignment; the
# Sinkhorn-family ops are Python custom ops that serve CUDA tensors too.
load_cpu()

from torchmatch.transport.matrix import ops  # noqa: E402
from torchmatch.transport.matrix._solve import (  # noqa: E402
    Backend,
    marginal_error,
    solve,
)

__all__ = ["Backend", "marginal_error", "ops", "solve"]
