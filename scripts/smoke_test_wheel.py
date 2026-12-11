"""
Smoke-test an installed torchmatch wheel; exit nonzero on any failure.

Checks that the CPU extensions load from the wheel (or, with
``TORCHMATCH_FORCE_JIT=1``, compile from its sources) and solve a small
problem.

Run it from outside the source tree, so that ``import torchmatch`` resolves
to the installed wheel::

    cd tests && python ../scripts/smoke_test_wheel.py
"""

from __future__ import annotations

import torch
import torchmatch
from torchmatch._native import find_library
from torchmatch.assignment._loader import PACKAGE_DIR, force_jit


def main() -> None:
    print(f"torchmatch {torchmatch.__version__} from {PACKAGE_DIR}")
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda})")
    if not force_jit():
        for stem in ("_assignment_cpu_impl", "_transport_cpu_impl"):
            path = find_library(PACKAGE_DIR, stem)
            assert path is not None, f"the wheel has no prebuilt {stem}"
            print(f"prebuilt {path.name}")

    cost = torch.rand(8, 8, dtype=torch.float64)
    assert torchmatch.assignment.solve(cost).shape == (8,)
    plan = torchmatch.transport.matrix.solve(cost, backend="exact_emd")
    assert plan.shape == (8, 8)
    # An error raised in C++ must reach Python as a RuntimeError with its
    # message, across the stable ABI.
    try:
        torch.ops.assignment.jonker_dense(torch.zeros(4, 4, dtype=torch.int32))
    except RuntimeError as exc:
        error = str(exc)
    else:
        error = "no error"
    if "float32 or float64" not in error:
        msg = f"an int32 cost did not raise the dtype error of the C++ op: {error}"
        raise AssertionError(msg)
    print("CPU solvers: OK")


if __name__ == "__main__":
    main()
