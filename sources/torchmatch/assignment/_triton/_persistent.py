"""
Shared host-side helpers of the persistent Triton solvers.

The Munkres, Lawler, and Hybrid solvers each run their step machine in
cooperative launches whose programs meet at device-wide barriers. They keep
their buffers in a workspace per problem side and device, cached here; each
workspace carries a lock, held for a whole solve, so that concurrent solves
from several threads never share buffers.
"""

from __future__ import annotations

import collections
import threading
from collections.abc import Callable
from typing import Any

import torch

__all__ = [
    "WorkspaceCache",
    "check_not_capturing",
    "device_index",
    "next_pow2",
    "resident_programs",
]


def next_pow2(n: int) -> int:
    """Smallest power of two at least ``n`` (1 for ``n <= 1``)."""
    return 1 << max(0, (n - 1).bit_length())


def device_index(device: torch.device) -> int:
    """Index of a CUDA device, resolving the current device for ``cuda``."""
    return device.index if device.index is not None else torch.cuda.current_device()


def check_not_capturing(name: str) -> None:
    """Raise inside CUDA graph capture, where the solvers' host reads are illegal."""
    if torch.cuda.is_current_stream_capturing():
        msg = (
            f"{name} reads flags back to the host between steps and cannot run "
            "inside CUDA graph capture (for example under "
            'torch.compile(mode="reduce-overhead")); call it outside the '
            "captured region, or use the JV solver, which can be captured."
        )
        raise RuntimeError(msg)


def resident_programs(compiled: Any, device: torch.device, per_sm: int) -> int:
    """
    Programs of a compiled kernel that fit on ``device`` at once.

    At most ``per_sm`` per multiprocessor, limited by threads, registers, and
    shared memory. Returns ``per_sm`` per multiprocessor when the compiled
    kernel does not report its resources; the cooperative launch then fails
    rather than deadlocks if the grid does not fit.
    """
    props = torch.cuda.get_device_properties(device)
    sms = props.multi_processor_count
    try:
        compiled._init_handles()
        threads = 32 * compiled.metadata.num_warps
        regs = max(int(compiled.n_regs), 1) * threads
        shared = max(int(compiled.metadata.shared), 1)
    except (AttributeError, TypeError, ValueError):
        return per_sm * sms
    fits = min(
        per_sm,
        getattr(props, "max_threads_per_multi_processor", 1536) // threads,
        getattr(props, "regs_per_multiprocessor", 65536) // regs,
        getattr(props, "shared_memory_per_multiprocessor", 1 << 16) // shared,
    )
    return max(fits, 0) * sms


class WorkspaceCache[W]:
    """A thread-safe cache of the most recently used workspaces."""

    def __init__(self, build: Callable[..., W], capacity: int = 4) -> None:
        self._build = build
        self._capacity = capacity
        self._items: collections.OrderedDict[tuple[int, int], W] = (
            collections.OrderedDict()
        )
        self._building: dict[tuple[int, int], threading.Event] = {}
        self._lock = threading.Lock()

    def get(self, size: int, device: torch.device) -> W:
        """Return the workspace of ``(size, device)``, building it on first use."""
        key = (size, device_index(device))
        while True:
            with self._lock:
                workspace = self._items.get(key)
                if workspace is not None:
                    self._items.move_to_end(key)
                    return workspace
                inflight = self._building.get(key)
                if inflight is None:
                    event = threading.Event()
                    self._building[key] = event
                    break
            inflight.wait()

        # Build outside the cache lock so concurrent threads requesting
        # different (size, device) keys do not serialize on Triton warmup.
        workspace_built: W | None = None
        try:
            workspace_built = self._build(size, torch.device("cuda", key[1]))
        finally:
            with self._lock:
                self._building.pop(key, None)
                if workspace_built is not None:
                    self._items[key] = workspace_built
                    self._items.move_to_end(key)
                    while len(self._items) > self._capacity:
                        # A workspace in use elsewhere stays alive through its reference.
                        self._items.popitem(last=False)
                event.set()
        return workspace_built
