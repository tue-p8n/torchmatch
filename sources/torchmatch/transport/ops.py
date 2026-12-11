"""
Direct op handles for ``torch.ops.transport.*`` (convenience re-export).

Forwards every attribute lookup to :mod:`torchmatch.transport.matrix.ops`.
"""

from __future__ import annotations

import typing

from torchmatch.transport.matrix import ops as _matrix_ops


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_matrix_ops)))


def __getattr__(name: str) -> typing.Any:
    return getattr(_matrix_ops, name)
