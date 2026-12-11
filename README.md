<img src="https://tue-p8n.github.io/torchmatch/logo.svg" alt="torchmatch" height="40" />

Solvers for assignment and optimal-transport problems on top of
PyTorch. Call `torchmatch.assignment.solve(cost)` or
`torchmatch.transport.matrix.solve(cost)` and ship, or call a
specific op when you want to choose the kernel. The ops share the
`torch.ops.assignment` and `torch.ops.transport` namespaces, both
trace under `torch.compile`, and both run on CPU and CUDA (the
`transport.samples` face is CUDA-only).

**Documentation**: <https://tue-p8n.github.io/torchmatch/>. Tutorials and API reference.

## Install

```bash
pip install torchmatch
```

That is the only install path.
PyPI carries stable-ABI CPU wheels (`cp312-abi3`)
that serve every machine, CPU-only or with a GPU,
plus a source distribution (`sdist`).
On a platform without a matching wheel,
the sdist compiles the C++ CPU kernels at the first import
and caches the result.

The GPU solvers are Triton kernels, compiled at their first use.
Triton is not a declared dependency:
PyTorch's Linux CUDA wheels already install a matching Triton,
and elsewhere `pip install triton` (a version that matches your PyTorch) adds it.
Without Triton, GPU solves fall back to the CPU or PyTorch solver with a one-time warning
(see [Usage](#usage)).

The [migration guide](https://tue-p8n.github.io/torchmatch/quickstart/migrating)
lists every change from 1.x.

## Usage

`torchmatch.assignment.solve` validates the input,
picks a solver by device and shape,
and returns a tensor whose rank is `cost.ndim - 1`:

```python
import torch
from torchmatch.assignment import resolve_backend, solve

cost = torch.rand(32, 32)
row_to_col = solve(cost)                        # CPU JV (jonker_dense)

gpu_cost = cost.cuda()
row_to_col = solve(gpu_cost)                    # JV on a CPU copy, result back on the GPU
row_to_col = solve(gpu_cost, same_device=True)  # Triton JV on the GPU
resolve_backend(gpu_cost)                       # 'cpu:jonker_dense'

batched = solve(torch.rand(8, 16, 16))          # (B, N) packed result
```

The automatic choice (`Backend.AUTO`, and `Backend.JONKER`, which routes the same way)
always runs a Jonker-Volgenant (JV) solver;
it only decides where that solver runs:

| Cost                                                      | Solver                                                                                                                     |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| CPU tensor                                                | CPU JV (`jonker_dense` / `jonker_dense_batch`)                                                                             |
| GPU, inside `torch.compile` tracing or CUDA graph capture | Triton JV on the device, without a host check; without Triton, the PyTorch solver under tracing and an error under capture |
| GPU, `same_device=True`                                   | Triton JV; without Triton, the PyTorch solver with a one-time warning                                                      |
| GPU, single problem                                       | Triton JV if wide (columns at least 2 × rows) and at least 65536 cells, else a CPU JV round trip                           |
| GPU, batch                                                | Triton JV if at least 64 problems of at least 1024 cells each, or rectangular, else a CPU JV round trip                    |
| GPU, no Triton                                            | CPU JV round trip                                                                                                          |

The result always lands on the cost's device;
a round trip copies the result back.
`same_device=True` keeps the solve on the GPU and never copies to the host.
The thresholds were measured on an RTX 3050 Laptop GPU with a Ryzen 9 5900HX.
Environment variables, read once at import, override them:
`TORCHMATCH_TRITON_MIN_CELLS` (65536),
`TORCHMATCH_TRITON_MIN_ASPECT` (2),
`TORCHMATCH_TRITON_MIN_BATCH` (64),
and `TORCHMATCH_TRITON_MIN_BATCH_CELLS` (1024).

Pass `backend=` to pick a solver yourself:
`Backend.AUTO`, `.JONKER`, `.MUNKRES`, `.LAWLER`, `.HYBRID`, `.GREEDY`, or `.TORCH`.
Munkres, Lawler, Hybrid, the PyTorch solver, and greedy are never picked automatically.
`resolve_backend(cost, backend=..., same_device=...)` returns the solver `solve` would run:
`"jonker_dense"` or `"jonker_dense_batch"`,
prefixed with `"cpu:"` for a CPU round trip,
or `"torch"` for the PyTorch solver.
Pass `unpack=True` to get matched pairs and unmatched rows and columns
as a tuple instead of a single mapping.
Every solver returns an `int64` row-to-column mapping of length `N`;
`-1` marks an unmatched row.

The individual ops remain exported
for callers who want kernel-level control or are benchmarking:

```python
from torchmatch.assignment.ops import hybrid, jonker_dense, lawler, munkres

jonker_dense(cost)                       # CPU JV
jonker_dense(cost.cuda())                # Triton JV on the GPU
munkres(cost.cuda())                     # persistent Triton solvers, CUDA only
lawler(cost.cuda())
hybrid(cost.cuda())
```

The same ops live at `torch.ops.assignment.<op>`,
useful inside `torch.compile` regions or when dispatching by name.
The CPU extension loads at import;
its loader stays exported and idempotent:

```python
from torchmatch.assignment import load_cpu

load_cpu()                               # already ran at import; no-op
```

## Transport

The sibling `torchmatch.transport` namespace ships continuous
optimal-transport solvers under two sub-packages.

The matrix face takes a `(N, M)` or `(B, N, M)` cost matrix and
returns a transport plan (or scalar divergence). Four backends:
`LOG_SINKHORN` (default), `SINKHORN_DIVERGENCE`,
`UNBALANCED_SINKHORN`, and `EXACT_EMD` (network simplex, CPU-only).
All other backends run on both CPU and CUDA.

```python
import torch
from torchmatch.transport.matrix import Backend, solve

cost = torch.rand(64, 64)
log_plan = solve(cost, reg=0.1, n_iter=200)            # default LOG_SINKHORN
plan_exact = solve(cost, backend=Backend.EXACT_EMD)    # CPU-only
```

The samples face takes two point clouds `(N, D)` and `(M, D)` and
returns a scalar OT loss; squared-Euclidean cost is computed on the
fly via Triton kernels. CUDA-only.

```python
from torchmatch.transport.samples import loss

x = torch.randn(1024, 8, device="cuda")
y = torch.randn(1024, 8, device="cuda")
sloss = loss(x, y, blur=0.05)
sdiv  = loss(x, y, blur=0.05, debias=True)             # Sinkhorn divergence
sunb  = loss(x, y, blur=0.05, reach=1.0)               # unbalanced
```

The individual matrix-face ops are exported for kernel-level control:

```python
from torchmatch.transport.matrix.ops import (
    log_sinkhorn, sinkhorn_divergence, unbalanced_sinkhorn, exact_emd,
)

log_sinkhorn(cost.unsqueeze(0), 0.1, 200, a, b, None, None)
```

The same ops live at `torch.ops.transport.<op>`.
The CPU extension loader stays exported and idempotent
for preforked workers and latency-sensitive serving:

```python
from torchmatch.transport import load_cpu

load_cpu()
```

See the [documentation](https://tue-p8n.github.io/torchmatch/) for full API reference.

## Ops

### Jonker-Volgenant family, single problem

Successive shortest path (Dijkstra-like search over reduced costs).
Accepts rectangular `(N, M)` cost matrices in float32 or float64.

| Op             | Devices    | Variant                                                                             |
| -------------- | ---------- | ----------------------------------------------------------------------------------- |
| `jonker_dense` | CPU + CUDA | CPU: AVX2 flat-pointer inner loop, rectangular-capable. CUDA: the Triton JV solver. |

### Jonker-Volgenant family, batched

| Op                            | Devices    | Notes                                                                                                |
| ----------------------------- | ---------- | ---------------------------------------------------------------------------------------------------- |
| `jonker_dense_batch`          | CPU + CUDA | CPU: `parallel_for` over per-problem `jonker_dense`. CUDA: the Triton JV solver.                     |
| `jonker_dense_batch_unpacked` | CPU        | Returns `(matches, unmatched_rows, unmatched_cols, n_matched)`, avoiding a per-problem Python unpack |

The Triton JV solver runs one Triton program per problem in a single kernel launch.
It takes any shape (square, wide, or tall; tall problems are solved transposed),
any layout or strides,
and sides up to 32768.
It solves float32 costs in float32 and float64 costs in float64.
In eager use, the host reads the NaN, `-inf`, and overflow flags once after the launch.

### Primed-zeros Hungarian ops (CUDA only)

Three persistent Triton solvers of the primed and starred zeros sub-family of the Hungarian method.
Each runs its step machine in cooperative launches
whose programs meet at device-wide barriers,
so it needs a GPU on which all programs of the launch are resident at once;
otherwise the cooperative launch fails rather than deadlocks.
Every loop has an iteration cap, every pointer walk a step limit,
and every barrier a spin limit, which raise instead of hanging.
Concurrent calls from several threads are safe:
each cached workspace carries a lock.

| Op        | Precision              | Variant                                                                                                                     |
| --------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `munkres` | float32                | Munkres' classical single-path augmentation over starred and primed zeros                                                   |
| `lawler`  | float64                | Lawler's tree augmentation: a breadth-first search finds every vertex-disjoint augmenting path per outer iteration          |
| `hybrid`  | float32, float64 duals | Adaptive: classical single-path augmentation after an iteration that added more than one match, tree augmentation otherwise |

### PyTorch solver

`backend="torch"` runs the same JV algorithm written in plain PyTorch,
on any device.
`solve` runs it eagerly,
or as one graph of nested `while_loop` operators inside `torch.compile` tracing.

## torch.compile / torch.export

Every op carries a FakeTensor kernel.
Inside `torch.compile` tracing,
the Triton JV kernel is traced into the compiled graph,
and works with `fullgraph=True` and `mode="reduce-overhead"`.
Inside `torch.compile` tracing and CUDA graph capture (`torch.cuda.graph`),
the JV solver cannot read flags on the host, so it skips the check:
an invalid problem (NaN, `-inf`, or a sentinel overflow) returns `-1` in every row
instead of raising,
and the valid problems of the same batch are solved normally.
`solve(..., unpack=True)` on a single 2-D problem cannot be captured,
since its output sizes depend on the result;
unpack a batch instead.

`munkres`, `lawler`, and `hybrid` read flags back to the host between steps.
They carry the `cudagraph_unsafe` tag
and raise a clear `RuntimeError` inside CUDA graph capture.
They work under `torch.compile` as opaque ops,
but not under `mode="reduce-overhead"` capture.

## Build modes

The CPU loaders prefer a prebuilt library shipped in the wheel
(`.so`, or `.pyd` on Windows)
and fall back to JIT-compiling the C++ sources
via `torch.utils.cpp_extension.load`.
Both paths register the same `torch.ops.assignment.*` and `torch.ops.transport.*` ops;
the choice is invisible to callers.
No build step involves CUDA.

### Building wheels

```bash
# default: no compiled extension; the C++ sources compile at first import
pip wheel . -w dist/

# precompiled CPU extensions
TORCHMATCH_BUILD_CPU=1 TORCHMATCH_BUILD_TRANSPORT=1 pip wheel . -w dist/

# precompiled against the stable LibTorch ABI and Python's limited API (cp312-abi3)
TORCHMATCH_BUILD_CPU=1 TORCHMATCH_BUILD_TRANSPORT=1 TORCHMATCH_BUILD_STABLE_ABI=1 \
  pip wheel . -w dist/
```

The build system pairs `setuptools` with `torch.utils.cpp_extension.BuildExtension`.
`TORCHMATCH_BUILD_CPU=1` builds the Jonker-Volgenant CPU kernel,
`TORCHMATCH_BUILD_TRANSPORT=1` the network-simplex exact-EMD CPU kernel,
and `TORCHMATCH_BUILD_STABLE_ABI=1` adds Python's limited ABI (`cp312-abi3`).
`TORCHMATCH_BUILD_CUDA` is no longer supported; `setup.py` raises if it is set.
Sdists ship the C++ sources under `sources/torchmatch/assignment/cpu/`
and `sources/torchmatch/transport/matrix/cpu/`,
and wheels carry the same files as package data,
so the JIT path works on any machine without a matching wheel.

### Runtime overrides

- `TORCHMATCH_FORCE_JIT=1`: skip the prebuilt CPU libraries
  and recompile from source via `cpp_extension.load`.
  Useful during development and for diagnosing ABI mismatches.
- `TORCHMATCH_TRITON_MIN_CELLS`, `TORCHMATCH_TRITON_MIN_ASPECT`,
  `TORCHMATCH_TRITON_MIN_BATCH`, `TORCHMATCH_TRITON_MIN_BATCH_CELLS`:
  the GPU routing thresholds of `solve` (see [Usage](#usage)).
- `TORCHMATCH_NO_EXPERIMENTAL_WARNING=1`: hide the one-time warning
  about the prototype `while_loop` mode of the PyTorch solver.

## Development environment

The `flake.nix` pins Python 3.13, uv, and a chosen CUDA toolkit. Dev
shells build the variant venv from `uv.lock` via `uv2nix`, so the Python
environment is ready without running `uv sync`. With direnv:

```bash
direnv allow                      # picks devShells.default = cu128
NIX_DEVSHELL_NAME=cpu  direnv reload
NIX_DEVSHELL_NAME=cu130 direnv reload
```

Without direnv:

```bash
nix develop                       # default = cu128
nix develop .#cpu                 # CPU-only torch
nix develop .#cu126
nix develop .#cu130
nix develop .#cu134
```

Once inside the shell, the variant venv and `just` are already on `PATH`.
Run `uv sync --extra <variant> --all-groups` once
when editing `sources/` directly in editable mode.

Project tasks live in `justfile`:

```bash
just                              # list every recipe
just test                         # run the test suite (forwards pytest flags/paths)
just lint                         # ruff check .
just fmt                          # treefmt (ruff, prettier, clang-format, nix)
just docs-serve                   # Docyard dev server at 127.0.0.1:3000
just docs-build                   # static build into dist/
```

For a Nix-built artifact of the package with its C++ CPU extensions:

```bash
nix build .#torchmatch            # against the CPU torch
nix build .#torchmatchWithCuda    # against the CUDA torch of pkgs.cudaPackages
```

The result tree contains `result/lib/python3.13/site-packages/torchmatch/`
with the per-family CPU extension `.so` files
(`_assignment_cpu_impl*.so` and `_transport_cpu_impl*.so`).
The GPU solvers are Triton kernels in Python,
so no variant carries a compiled CUDA extension.
These artifacts are intended for vendoring or for serving from a Nix binary cache.
For an interactive Python session that runs the GPU solvers,
use `nix develop`
(the dev shell exposes the host's libcuda via `/run/opengl-driver/lib`);
the package derivations do not bundle the CUDA runtime libraries.

The PyPI wheel and sdist are built by the manylinux container pipeline
in `.github/workflows/release.yml`;
the `nix build` outputs above are independent of that pipeline
and intended for local reproducibility.
