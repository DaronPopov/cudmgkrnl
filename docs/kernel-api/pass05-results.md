# Kernel API PASS 05 results

## Outcome

PASS 05 is qualified on the tested configuration: the production persistent cooperative dispatcher
executes developer-authored Independent device bodies through `Runtime::submit()`. The same typed
body definitions also execute through the ordinary CUDA adapter. Runtime remains the only authority
for registration, buffer validation, allocation pins, submission records, ring tickets, completion,
epoch retirement and recovery.

Qualification is limited to CUDA Toolkit/NVCC 13.4.92, NVIDIA GeForce RTX 3070 (`sm_86`), GNU C++
15.2, CMake 4.2.3, and the tested Debug/Release builds. This pass does not qualify other CUDA
toolchains, GPU architectures, context switching, device image unload/reload, or arbitrary CUDA
features inside developer bodies.

## Registration and public API

`Runtime::register_kernel(kernel, typed_arguments...)` resolves the compile-time adapter's device
entrypoint while the Runtime has selected its configured CUDA device and before a persistent epoch
starts. The generated resolver reads a device symbol with `cudaMemcpyFromSymbol`; callers never pass
a host or device function address. Runtime stores that pointer in a fixed, 64-entry per-Runtime
registration table, keyed by the body and typed argument specialization. This makes the pointer's
device association and Runtime lifetime explicit and prevents an unregistered address from entering
a command.

The same descriptor and argument *types* must be registered before `begin_epoch()` and used for
resident submissions. Argument values supplied to registration are only type witnesses. Calling
`register_kernel` while an epoch is active is rejected. Registering before the persistent launch also
avoids CUDA symbol-copy work while the cooperative grid occupies device resources. Ordinary
submissions do not require registration.

Representative usage:

```cpp
struct Scale {
  using contract = cudmgkrnl::mapping::IndependentContract;
  __device__ void operator()(cudmgkrnl::mapping::IndependentContext i,
                             const float* x, float* y, float scale) const {
    const auto index = i.global_index();
    y[index] = x[index] * scale;
  }
};

auto scale = cudmgkrnl::mapping::make_kernel<Scale>();
runtime.register_kernel(scale, cudmgkrnl::read<float>(input),
                        cudmgkrnl::write<float>(output), cudmgkrnl::scalar(0.5F));
auto epoch = runtime.begin_epoch();
auto submission = runtime.submit(scale, geometry, cudmgkrnl::read<float>(input),
                                 cudmgkrnl::write<float>(output), cudmgkrnl::scalar(0.5F));
runtime.wait(submission);
runtime.drain_epoch(epoch);
```

The developer body and Runtime template calls must be compiled in a CUDA `.cu` translation unit so
NVCC can instantiate both the ordinary `__global__` adapter and resident `__device__` entry.

## Generic command and production dispatch

`DeviceOperation::RegisteredIndependent` was added without replacing the built-in operation values or
argument structures. Its argument member contains a device function pointer and a fixed 128-byte
payload aligned to 16 bytes. The generic argument pack stores validated device pointers and scalar
values in the same type-derived, aligned field layout used by the ordinary adapter. Runtime checks
the existing 128-byte, 16-byte alignment, and eight-binding limits. The payload lives in the mapped
ring command slot until its ticket is completed.

`DeviceCommand` increased from 48 to 160 bytes. The production `PersistentCommandRing` increased
from 57,408 to 172,096 bytes (114,688 bytes more, due to the 1,024 larger command slots). This is a
fixed inline cost; submission still performs no per-binding allocation and creates no additional
queue.

The actual `persistent_kernel` continues to select tickets and run the existing cooperative
protocol. `SumFloat` continues through its collective partial/reduction branch. The generic call
uses the existing non-collective logical-index loop and `execute_device_command` switch. It executes
every in-range logical index using the same `IndependentContext` contract and CTA-strided mapping as
the ordinary/resident built-ins. Every CTA reaches the pre-existing work grid barrier before the
leader release-publishes completion; the following grid barrier and ticket protocol remain intact.
No body can publish completion, perform a grid barrier, or reuse the ring slot.

## Admission, publication, and lifetime

For a resident typed submission, Runtime validates geometry and pack bounds, confirms active epoch
ownership and queue capacity, looks up the previously registered device entry, validates each
Runtime handle/generation/extent/access and the full alias policy, and resolves handles to device
addresses. Duplicate read bindings retain their logical positions in the pack but contribute one
submission-level allocation reference. Invalid registration or binding is rejected before pinning
and before publication.

Runtime constructs the complete command payload locally, then acquires the existing record's
distinct allocation references and enqueues that record through the existing bounded queue. Only
after those steps does it copy the complete command into the mapped ring slot and release-publish
the next ticket with the existing system-scope atomic protocol. The dispatcher acquire-observes the
ticket. `wait()` observes the existing completed counter; only then does Runtime release references
through the existing record retirement path. Ring reuse is still bounded by `published - completed`
and the existing 1,024-slot ring.

Wait timeout, CUDA query failure, drain timeout, injected recovery synchronization failure, and
shutdown with pending generic work were exercised. Unconfirmed work remains outstanding with its
record and ring retained. Recovery synchronization is required before references or mapped command
storage can be retired. Generic submissions do not have a separate failure or cleanup path.

## Execution and unsupported capabilities

Supported bodies are compile-time registered, stateless `IndependentContract` bodies. They may use
logical context, typed Runtime buffer bindings and supported scalar parameters. They may not rely on
block or grid barriers, shared memory, arbitrary collectives, dynamic parallelism, nested `__global__`
launches, runtime-loaded PTX, or unregistered entrypoints. The Runtime validates declared handles
and lifetimes; it cannot sandbox a body that accesses out-of-contract memory, races, diverges, or
does not terminate.

## Build and device-link contract

Production `cudmgkrnl_runtime` and `cudmgkrnl_runtime_test` static libraries now use
`CUDA_SEPARABLE_COMPILATION ON` and `CUDA_RESOLVE_DEVICE_SYMBOLS OFF`. CUDA client targets containing
registered bodies participate in separable compilation, and the final CUDA-aware executable
resolves device symbols with `CUDA_RESOLVE_DEVICE_SYMBOLS ON`. All targets use the same explicit
`CUDMGKRNL_CUDA_ARCHITECTURES` value. Static archive inclusion alone is not sufficient: final device
linking must include the Runtime archive and the client CUDA objects/archive.

Clean Debug and Release builds both succeeded with NVCC 13.4.92 / GNU 15.2, architecture 86:

```sh
/usr/bin/cmake -S . -B build/kernel-api-pass05-gate-a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Debug \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
/usr/bin/cmake --build build/kernel-api-pass05-gate-a -j 4
/usr/bin/ctest --test-dir build/kernel-api-pass05-gate-a --output-on-failure -j 1

/usr/bin/cmake -S . -B build/kernel-api-pass05-release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
/usr/bin/cmake --build build/kernel-api-pass05-release -j 4
/usr/bin/ctest --test-dir build/kernel-api-pass05-release --output-on-failure -j 1
```

Applications using registered kernels must provide a CUDA-aware final link and device-link the
client entrypoints with the Runtime archive. Arbitrary build-system configurations have not been
qualified.

## Qualification evidence

Both Debug and Release CTest runs passed **22/22** tests. This includes the existing runtime host/GPU,
mapping, reduction, E2E, admission and recovery suites, plus the production Kernel API tests.
Developer kernels were checked through ordinary and resident paths with irregular sizes, distinct
argument layouts, non-default scalars, one/four/eight CTAs, eight distinct resident buffer
bindings, duplicate read bindings, and independent CPU oracles. A 1,025-command sequence wrapped
the production 1,024-slot ring. Mixed resident AddFloat/SumFloat work passed its CPU oracle; the
existing resident SAXPY, ClampedAffine and SumFloat tests also passed.

Focused resident and resident-fault runs passed Compute Sanitizer Memcheck, Racecheck and Synccheck.
All CUDA tests remain serialized through the existing `cudmgkrnl_cuda_device` resource lock. No
performance claim was measured or made.

## Qualification gates and remaining work

- **Gate A: passed.** Two developer bodies with different packs execute through the production
  dispatcher, using its actual cooperative launch, ticket selection, command acknowledgement, grid
  barriers, completion publication and retirement. Repetition, idle-to-active operation, ring wrap,
  CPU oracles and sanitizers passed.
- **Gate B: passed for the documented configuration.** Public submit uses the existing Runtime
  admission, allocation references, epochs, completion observation and recovery path. Ordinary and
  resident outputs match CPU references; built-ins and SumFloat remain covered by the regression
  suite.

Remaining qualification is for other GPU architectures/toolchains and external client build systems.
The 64-entry per-Runtime registration bound is fixed. Dynamic module unload/reload, device switching
after registration, arbitrary device synchronization, and device bodies outside the Independent
contract are unsupported.
