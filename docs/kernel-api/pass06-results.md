# Kernel API PASS 06 results

## Outcome

PASS 06 is qualified on the tested Linux host and CUDA configuration. A separately configured CMake
application finds and links the installed `cudmgkrnl::runtime` target, compiles two developer-defined
CUDA bodies in its own `.cu` translation unit, performs the final CUDA device link, and executes both
bodies through ordinary submission and an active resident epoch. All four result vectors match
independent CPU oracles for 1,031 logical elements.

Qualification applies to GNU C++ 15.2.0, CMake 4.2.3, CUDA Toolkit/NVCC 13.4.92, Compute Sanitizer
2026.3.0.0, NVIDIA driver 615.71.09, and NVIDIA GeForce RTX 3070 (compute capability 8.6, target `86`).
No other GPU architecture, driver branch, operating system, compiler, or CUDA Toolkit was tested.

## Public CMake contract

The root project now installs the production static Runtime, public `include/cudmgkrnl` headers, and
a minimal package config exporting `cudmgkrnl::runtime`. The imported target propagates the public
include directory, C++20/CUDA C++20 compile features, and `CUDA::cudart`. It intentionally does not
export private source or test dependencies. A client must compile CUDA separable code, set
`CUDA_RESOLVE_DEVICE_SYMBOLS ON` on the final executable, and set the same explicit
`CUDA_ARCHITECTURES` as the Runtime archive.

`examples/kernel_api/` is an independent CMake project. It uses `find_package(cudmgkrnl CONFIG
REQUIRED)` and only the installed public headers and `cudmgkrnl::runtime` target. `WeightedFour`
uses five logical buffers and a non-default bias; `Affine` uses two logical buffers and two
non-default scalar arguments. Each body runs in ordinary mode and in an active persistent epoch.
The application observes completion with `Runtime::wait()`, drains the epoch, downloads results,
checks independent CPU calculations and releases all Runtime-owned allocations before shutdown.

Clean external build steps (the final verification used separate build and prefix directories):

```sh
/usr/bin/cmake -S . -B build/pass06-installed-runtime \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX=/home/daron/cudmgkrnl/build/pass06-installed-prefix
/usr/bin/cmake --build build/pass06-installed-runtime --target cudmgkrnl_runtime -j 4
/usr/bin/cmake --install build/pass06-installed-runtime
/usr/bin/cmake -S examples/kernel_api -B build/pass06-installed-client \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/home/daron/cudmgkrnl/build/pass06-installed-prefix \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86
/usr/bin/cmake --build build/pass06-installed-client -j 4
build/pass06-installed-client/cudmgkrnl_kernel_api_external
```

The static archive build, install, independent configure, client compile/device link, and execution
all passed. CMake's generated device-link step explicitly ran before the host executable link.

## API contract review

The review confirmed the following implemented public boundaries:

- Bodies are stateless, trivially copyable functors declaring `IndependentContract`; exact `void`
  signature matching is compile-time checked by the typed `submit` and `register_kernel` templates.
- Arguments are typed `read<T>()`, `write<T>()`, `read_write<T>()`, or arithmetic `scalar(value)`.
  The body receives only Runtime-resolved buffer pointers and copied scalar values.
- The packed payload is bounded to 128 bytes and 16-byte alignment; logical buffer bindings are
  limited to eight before duplicate-allocation pin deduplication.
- Registration arguments are type witnesses only. Their buffer values are not validated or retained;
  actual submit bindings are fully validated. Registration is per Runtime, resolves the device
  entrypoint before epoch startup, and is limited to 64 specializations.
- Without an active persistent epoch, submit uses the ordinary `__global__` adapter. During an
  active compatible epoch it uses the registered device entrypoint in the production dispatcher.
  The body definition is the same in both cases.
- `wait()` remains the existing completion observation. Runtime rejects foreign, stale, released,
  undersized or forbidden-alias bindings before command publication and holds one reference per
  distinct allocation through confirmed completion or recovery.
- `LogicalGeometry` requires nonzero work extent and logical block size. The body is called once for
  each in-range logical index. Physical mapping is not a synchronization contract.
- Independent bodies cannot use barriers, collectives, shared memory, dynamic parallelism, nested
  `__global__` launch, unmanaged pointer arguments or runtime-loaded code. Runtime validates declared
  resources; it cannot sandbox a CUDA body that violates the contract internally.

Contract probes in the GPU API target use compile-time assertions for invalid scope, signature,
binding count, payload size, scalar types, alignment and access metadata. Runtime tests cover invalid
geometry, foreign/stale/released handles, insufficient extent, aliasing, unregistered resident
entries, incompatible registration timing, invalid completion-handle ownership, in-flight release,
queue capacity and fault/recovery behavior. These tests use the same Runtime path as built-in
operations.

## Qualification results

Clean Debug build and full configured suite:

```text
cmake -S . -B build/pass06-debug-final -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build build/pass06-debug-final -j 4
ctest --test-dir build/pass06-debug-final --output-on-failure -j 1
Result: 26/26 passed; 0 failed; 0 skipped.
```

Clean Release build and full configured suite:

```text
cmake -S . -B build/pass06-release-final -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Release -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build build/pass06-release-final -j 4
ctest --test-dir build/pass06-release-final --output-on-failure -j 1
Result: 26/26 passed; 0 failed; 0 skipped.
```

The 26 tests included host contracts, smoke/E2E, Runtime lifecycle and recovery, mapping and
reduction, Kernel API ordinary/resident/fault tests, the isolated device-link probe, the new external
consumer, and Memcheck/Racecheck/Synccheck runs for the Kernel API, resident fault path, isolated
probe, and external consumer. All CUDA CTests use `cudmgkrnl_cuda_device` with `RUN_SERIAL`; they
were run sequentially. The Runtime regression coverage for AddFloat, SAXPY, ClampedAffine, SumFloat,
mixed commands, sequential epochs and ring reuse passed in the existing suite. SumFloat remains on
its built-in collective branch.

The separately installed client executable was also run directly under Compute Sanitizer after the
clean package build:

```sh
/usr/local/cuda-13.4/bin/compute-sanitizer --tool memcheck --error-exitcode 99 \
  build/pass06-installed-client/cudmgkrnl_kernel_api_external
/usr/local/cuda-13.4/bin/compute-sanitizer --tool racecheck --error-exitcode 99 \
  build/pass06-installed-client/cudmgkrnl_kernel_api_external
/usr/local/cuda-13.4/bin/compute-sanitizer --tool synccheck --error-exitcode 99 \
  build/pass06-installed-client/cudmgkrnl_kernel_api_external
```

All three completed with zero reported errors or hazards and printed the ordinary/resident
CPU-oracle success result.

No tests were skipped or failed. No stress/soak/performance suite was run; these are outside this
pass's acceptance criteria. The three warnings emitted while compiling the existing compile-time
negative fixture bodies (`NineBufferBody`, `NoBufferBody`, `WrongScopeBody`) are unused-device-body
warnings; builds and tests succeeded. No performance claim is made.

## Files and limitations

The public CMake package surface is deliberately small: one exported static target and one config
file, with no component system, runtime plugin manager, or device-image discovery. A client must use
a CUDA-aware final link. Matching architecture values and executable/device-image lifetime are
caller build responsibilities. Registration remains executable-local and bounded to 64 typed
specializations per Runtime. Developer CUDA bodies remain trusted code within the Independent
contract; block synchronization, collectives and raw pointers are unsupported. The evidence does not
extend beyond the exact tested setup above.

PASS 06 leaves the execution algorithms unchanged. The next architectural direction should be a
separately scoped API review for richer memory regions or explicit kernel metadata only if a concrete
consumer requires it; block and collective semantics need their own contract and cannot be inferred
from Independent dispatch.
