# cudmgkrnl

`cudmgkrnl` is an experimental C++20/CUDA runtime built around Existence Before Use (EBU). It
provides runtime-owned CUDA memory-pool allocations, generation-safe buffer handles, bounded
submission and completion, an optional cooperative persistent dispatcher, and a public API for
developer-authored Independent CUDA C++ kernels. The reference execution path launches one CUDA
kernel per workload; persistent execution must be activated explicitly.

The implementation favors explicit ownership and bounded behavior over generality. It supports one
CUDA device, one runtime-owned stream, and one memory pool. Persistent mode defaults to one CTA and
can be configured for a bounded cooperative grid of resident CTAs; it uses the Runtime's mapped
pinned command ring. Buffers must be prepared before activation; allocation, transfer,
release, and ordinary synchronization are unavailable until the dispatcher drains. See [the
architecture guide](docs/architecture.md) for ownership, synchronization, cleanup, and future work.

The public headers remain under `include/cudmgkrnl` and use the `cudmgkrnl` C++ namespace. The
repository and CMake project are named `cudmgkrnl`.

## Requirements

- CMake 3.25 or newer
- C++20 compiler
- CUDA Toolkit with NVCC and a compatible CUDA driver/device
- Ninja

The supplied Debug and Release presets target CUDA architecture 86, matching the RTX 3070 used for
physical integration testing. Override `CUDMGKRNL_CUDA_ARCHITECTURES` when configuring for another
GPU. Set `CUDACXX` to the full path of `nvcc` if it is not on `PATH`. If `cmake` or `ctest` fails
with `ModuleNotFoundError: No module named 'cmake'`, a broken Python wrapper is shadowing the system
tools; use `/usr/bin/cmake` and `/usr/bin/ctest`, or put `/usr/bin` before `~/.local/bin` in `PATH`.

## Build and test

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug

cmake --preset release
cmake --build --preset release
ctest --preset release
```

The CUDA smoke and runtime GPU integration tests require a compatible GPU. CTest marks them skipped
when no CUDA device is available; a skipped test is not evidence of GPU execution. The host lifecycle
test does not require a GPU.

The permanent public-API E2E harness and its suite descriptions are in
[docs/testing.md](docs/testing.md). CTest runs its fast smoke profile serially with the other
GPU-heavy test targets. Broader integration, seeded stress, soak, and performance profiles are
opt-in:

```sh
build/release/cudmgkrnl_e2e --list
build/release/cudmgkrnl_e2e --suite integration
build/release/cudmgkrnl_e2e --suite stress --seed 20261106 --iterations 2000
build/release/cudmgkrnl_e2e --suite performance --warmup 5 --samples 40 \
  --json reports/run.json --csv reports/run.csv
```

PASS 07 adds a separate sustained CUDA execution harness. Its bounded fast profile is part of the
configured CTest suite; extended (10,000 submissions per path and 1,000 epochs) and duration-based
soak profiles are opt-in:

```sh
build/debug/cudmgkrnl_kernel_api_stress --profile fast --seed 20261108
build/debug/cudmgkrnl_kernel_api_stress --profile extended --seed 20261108
build/debug/cudmgkrnl_kernel_api_stress --profile soak --duration-sec 600 --seed 20261108
```

PASS 08's controlled ordinary/resident benchmark is built as
`cudmgkrnl_kernel_api_benchmark`; usage, workload names, timing fields and sweep options are in
[the benchmark guide](benchmarks/kernel_api/README.md). Its qualification data is in
[PASS 08 results](docs/kernel-api/pass08-results.md).

PASS 09's opt-in resident diagnostic tools and measurement limits are documented in
[the diagnostic guide](docs/kernel-api/diagnostics/README.md) and [PASS 09 results](docs/kernel-api/pass09-results.md).

Register extended stress with `-DCUDMGKRNL_ENABLE_EXTENDED_STRESS=ON`; register a CTest soak with
`-DCUDMGKRNL_SOAK_DURATION_SEC=600`. The harness and result interpretation are described in
[docs/testing.md](docs/testing.md) and [PASS 07 results](docs/kernel-api/pass07-results.md).

## Current scope

- Runtime lifecycle with one owned CUDA stream and no device reset.
- Runtime-owned buffers backed by one CUDA memory pool, with a logical allocation budget.
- Opaque buffer and submission identities validated by runtime ownership and generations.
- Bounded built-in `AddFloat`, SAXPY, clamped affine and `SumFloat` operations with buffer pinning
  and completion tracking.
- Developer-authored, stateless CUDA C++ `IndependentContract` bodies with typed Runtime buffer
  bindings and arithmetic scalar arguments. The same body can run through ordinary submission or
  the persistent dispatcher after explicit registration.
- Opt-in persistent dispatch through a bounded host/device command ring, with cooperative drain.
- Sequential generation-safe execution epochs over that dispatcher; allocations remain runtime-owned
  and can survive epoch retirement.
- Native C++20 public-API E2E, seeded stress, soak, and performance harness built with CMake.

Multiple active epochs, multiple pools or streams, custom suballocation, block-scope developer
kernels, developer collectives, and multi-GPU execution are not implemented. The supported
developer-kernel contract and its restrictions are documented in the
[Kernel API architecture](docs/kernel-api/architecture.md).

## Kernel API and external clients

Include `cudmgkrnl/kernel.hpp`, link the exported CMake target `cudmgkrnl::runtime`, and compile
the client body in a CUDA `.cu` translation unit. Client executables need CUDA separable compilation
and final device linking, with the same explicitly selected architecture as the Runtime library.
The [standalone example](examples/kernel_api/README.md) documents installation and external
consumption. The tested configuration is CUDA 13.4.92, GNU C++ 15.2, CMake 4.2.3 and RTX 3070
compute capability 8.6; this evidence does not qualify other architectures or toolchains.

## Formatting

The repository uses `.clang-format` for C++ and CUDA sources. Install the pinned
formatter once, then format or check all owned sources (including new files):

```sh
uv tool install clang-format==21.1.8
python3 tools/format.py
python3 tools/format.py --check
```

Configured CMake builds also expose `format` and `format-check` targets when Python 3
is available. The script checks the formatter version for reproducible output and
covers `include`, `src`, `tests`, `examples`, and `benchmarks`; generated build trees
are excluded. Formatting does not run static analysis or change CMake/Python files.

## Experimental concurrent persistent commands

Enable both `RuntimeConfig::persistent_require_independent_commands` and
`persistent_concurrent_commands` to execute independent commands on separate worker
CTAs. `persistent_worker_ctas` selects workers; one additional scheduler CTA is
launched. Admission rejects conflicting allocation accesses, reductions, and more
than eight outstanding commands. Defaults preserve sequential execution. See the
[command window contract](docs/kernel-api/command-window.md) for ownership,
completion, recovery, tests and limitations. This mode has no measured throughput
advantage established yet.
