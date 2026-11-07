# cudmgkrnl

`cudmgkrnl` is an experimental C++20/CUDA runtime built around Existence Before Use (EBU). It
provides runtime-owned CUDA memory-pool allocations, generation-safe buffer handles, bounded
AddFloat and mapped-workload admission, and an optional cooperative persistent dispatcher. The
reference execution path launches one CUDA kernel per workload; persistent execution must be
activated explicitly.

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

## Current scope

- Runtime lifecycle with one owned CUDA stream and no device reset.
- Runtime-owned buffers backed by one CUDA memory pool, with a logical allocation budget.
- Opaque buffer and submission identities validated by runtime ownership and generations.
- Bounded `AddFloat`, SAXPY, and clamped affine admission with buffer pinning and completion tracking.
- Opt-in persistent dispatch through a bounded host/device command ring, with cooperative drain.
- Sequential generation-safe execution epochs over that dispatcher; allocations remain runtime-owned
  and can survive epoch retirement.
- Native C++20 public-API E2E, seeded stress, soak, and performance harness built with CMake.

Multiple active epochs, multiple pools or streams, custom suballocation, arbitrary developer
operations, and multi-GPU execution are not implemented.

## CUDA mapping package

`include/cudmgkrnl/mapping/` defines logical independent and block contexts plus typed mapped
workload descriptors. `Runtime::submit()` accepts SAXPY and clamped affine descriptors using opaque
buffer handles; within an active epoch the existing resident dispatcher executes them from its
bounded command ring. `RuntimeConfig::persistent_worker_ctas` selects 1, 2, 4, or 8 verified
cooperative CTAs on the RTX 3070, while the default remains one. Block synchronization remains
unsupported for mapped dispatch. See the
[language contract](docs/mapping/language-contract.md), [architecture](docs/mapping/architecture.md),
[execution model](docs/mapping/execution-model.md), [synchronization audit](docs/mapping/pass03-synchronization-audit.md),
[performance observations](docs/mapping/pass03-performance.md), and [PASS 03 results](docs/mapping/pass03-results.md).
