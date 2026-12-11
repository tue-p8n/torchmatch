# Changelog

## 2.0.0

torchmatch 2.0 replaces the 1.x CUDA C++ assignment kernels with Triton GPU kernels,
consolidates CPU solving on `jonker_dense`,
and ships one stable-ABI wheel per platform (`cp312-abi3`) via `pip install torchmatch`.
See [Migrating from 1.x](https://tue-p8n.github.io/torchmatch/quickstart/migrating)
for upgrade notes.

### Added

- Triton JV solver for CUDA `jonker_dense` and `jonker_dense_batch`
  (any shape, `float32` and `float64`, sides up to 32768,
  compatible with `torch.compile` and CUDA graph capture).
- Persistent Triton solvers for `munkres`, `lawler`, and `hybrid`.
- Pure-PyTorch JV solver (`backend="torch"`) for any device,
  plus `solve(..., same_device=True)` to prevent host copies on GPU/MPS tensors.
- Environment overrides (`TORCHMATCH_TRITON_MIN_CELLS`, `TORCHMATCH_TRITON_MIN_ASPECT`,
  `TORCHMATCH_TRITON_MIN_BATCH`, `TORCHMATCH_TRITON_MIN_BATCH_CELLS`) for GPU/CPU routing.
- `torchmatch.transport.ops` forwarding alias for `torchmatch.transport.matrix.ops`.
- Source-digest stamping and content-addressed JIT caching for compiled CPU extensions.
- Prebuilt `cp312-abi3` wheels for Linux and Windows targeting LibTorch's stable ABI.

### Changed

- `Backend.AUTO` and `Backend.JONKER` always run a JV solver
  (routing between Triton on GPU and CPU `jonker_dense` round trips);
  `munkres`, `lawler`, `hybrid`, `greedy`, and `torch` run only when requested.
- `resolve_backend()` returns `"jonker_dense"` / `"jonker_dense_batch"`,
  `"cpu:<op>"` for a CPU round trip, or `"torch"`.
- The `+inf` forbidden-pair sentinel is computed per problem in batches
  rather than once across the whole batch.
- Triton is imported lazily at first CUDA solve
  and falls back to CPU round trips (or the PyTorch solver when `same_device=True`)
  if unavailable.

### Removed

- 1.x CUDA C++ assignment kernels, `Backend.CUDA`, `TORCHMATCH_BUILD_CUDA`,
  and the empty `torchmatch.transport` CUDA extension.
- `jonker_scalar`, `jonker_compact`, `jonker_compact_batch`,
  and `jonker_compact_batch_unpacked` (consolidated on `jonker_dense*`).
- Per-CUDA variant wheels (`+cuXXX`), `--extra-index-url` package indexes,
  runtime CUDA binary downloads (`~/.cache/torchmatch`),
  and `load_cuda` (`load_cpu` remains).
