# cumgkrl

`cumgkrl` is an experimental C++20/CUDA runtime built around Existence Before Use (EBU). It
provides runtime-owned CUDA memory-pool allocations, generation-safe buffer handles, bounded
`AddFloat` workload admission, and an optional cooperative persistent dispatcher. The reference
execution path launches one CUDA kernel per workload; persistent execution must be activated
explicitly.

The implementation favors explicit ownership and bounded behavior over generality. It currently
supports one CUDA device, one runtime-owned stream, one memory pool, and one workload operation.
Persistent mode uses a single CUDA block and a mapped pinned command ring. Buffers must be prepared
before activation; allocation, transfer, release, and ordinary synchronization are unavailable
until the dispatcher drains. See [the architecture guide](docs/architecture.md) for ownership,
synchronization, cleanup, and future work.

The public headers remain under `include/megakernel` and use the `megakernel` C++ namespace. The
repository and CMake project are named `cumgkrl`.

## Requirements

- CMake 3.25 or newer
- C++20 compiler
- CUDA Toolkit with NVCC and a compatible CUDA driver/device
- Ninja

The supplied Debug and Release presets target CUDA architecture 86, matching the RTX 3070 used for
physical integration testing. Override `CUMGKRL_CUDA_ARCHITECTURES` when configuring for another
GPU. If NVCC is not on `PATH`, set `CUDACXX` to its full path before configuring.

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

## Current scope

- Runtime lifecycle with one owned CUDA stream and no device reset.
- Runtime-owned buffers backed by one CUDA memory pool, with a logical allocation budget.
- Opaque buffer and submission identities validated by runtime ownership and generations.
- Bounded `AddFloat` admission with buffer pinning and completion tracking.
- Opt-in persistent `AddFloat` dispatch through a bounded host/device command ring, with cooperative
  drain.

Execution epochs, epoch-specific authority, multiple pools or streams, custom suballocation, other
workload types, and multi-GPU execution are not implemented.
