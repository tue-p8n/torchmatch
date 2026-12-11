"""
Continuous optimal-transport (OT) solvers.

Two sub-packages:

- :mod:`torchmatch.transport.matrix`: cost-matrix in, plan / divergence
  out. The primary dispatcher; mirrors :mod:`torchmatch.assignment`.
- :mod:`torchmatch.transport.samples`: point-clouds in, scalar loss
  out. Backed by Triton kernels (CUDA-only).
"""

from __future__ import annotations

from torchmatch.transport.matrix._cpu import load_cpu

load_cpu()

from torchmatch.transport import matrix, ops, samples  # noqa: E402

__all__ = ["load_cpu", "matrix", "ops", "samples"]
