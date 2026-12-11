"""
Stable-ABI version floor shared by the build and the runtime JIT path.

Kept import-free so ``setup.py`` can load it without importing the package
(which would require ``torch`` at build-config time).
"""

from __future__ import annotations

# LibTorch stable API floor: torch 2.10 (0x020a_0000_0000_0000).
TORCH_TARGET_VERSION = "0x020a000000000000"

# Python limited ABI floor: 3.12 (0x030c_0000).
PY_LIMITED_API = "0x030c0000"
# Wheel tag matching PY_LIMITED_API; change both together.
PY_LIMITED_API_TAG = "cp312"

TORCH_TARGET_DEFINE = f"TORCH_TARGET_VERSION={TORCH_TARGET_VERSION}"
PY_LIMITED_API_DEFINE = f"Py_LIMITED_API={PY_LIMITED_API}"
TORCH_TARGET_FLAG = f"-D{TORCH_TARGET_DEFINE}"
PY_LIMITED_API_FLAG = f"-D{PY_LIMITED_API_DEFINE}"
