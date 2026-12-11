"""
Triton implementations of the GPU linear assignment solvers.

Each solver lives in its own module so :mod:`torchmatch.assignment._gpu`
can import only the requested algorithm on first use, without importing
Triton or decorating the remaining kernels eagerly.
"""
