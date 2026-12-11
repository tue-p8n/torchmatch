"""Shared pytest fixtures.

``import torchmatch`` loads the available extensions eagerly at package
init time, so no explicit ``load_*`` call is needed here.

Tests marked ``gpu`` need a CUDA device on which a Triton kernel compiles
and runs; they are skipped everywhere else, including CI.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import scipy.optimize as sp
import torch
import torchmatch  # noqa: F401  (eager extension load happens at import)
from _triton_guard import triton_kernel_compiles


def pytest_collection_modifyitems(items):
    marked = [item for item in items if "gpu" in item.keywords]
    if not marked or triton_kernel_compiles():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device with a working Triton")
    for item in marked:
        item.add_marker(skip)


@pytest.fixture
def ref_cost() -> Callable[[torch.Tensor], float]:
    """Return the optimal LAP cost of ``c`` via scipy as a float."""

    def _impl(c: torch.Tensor) -> float:
        r, col = sp.linear_sum_assignment(c.numpy())
        return float(c.numpy()[r, col].sum())

    return _impl
