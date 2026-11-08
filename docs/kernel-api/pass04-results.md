# Kernel API PASS 04 results

## Result

PASS 04 **partially qualifies** device-function-pointer dispatch and its CUDA device-link and
transport requirements on one RTX 3070 configuration. It does not prove execution through the
production `persistent_kernel` implementation: `tests/kernel_api/resident_probe/probe_dispatcher.cu`
is an isolated protocol probe which reproduces its ticket-selection, grid-rendezvous, completion,
and retirement pattern using the same CUDA cooperative-groups and system-scope atomic mechanisms.
That distinction keeps production command ABI and execution behavior untouched. The pointer,
argument, and linking mechanism is ready for a carefully bounded production integration experiment;
the actual production dispatcher substitution remains to be qualified in PASS 05.

Starting source baseline: `03267d5a132f77db3b402b96a14b9e030b326a5e` (`main`). The repository also
contained pre-existing deleted files under `docs/mapping/` and `docs/testing/`; they were not part of
this pass and were not staged.

## Mechanism selected

Each developer CUDA translation unit defines `__device__` bodies with a common device-callable
signature:

```cpp
using DeviceEntry = void (*)(std::uint64_t index, std::uint32_t logical_block_size,
                             const unsigned char* payload);
```

The client translation unit defines device variables initialized with the addresses of its device
functions. Host code reads those values with `cudaMemcpyFromSymbol`. It does not reinterpret a host
function pointer. The resulting device entry values are copied into a mapped host/device command
slot and indirectly called by resident device threads. The experiment records the pointer bits seen
by the dispatcher and checks them against the acquired values.

This mechanism works for the two separately compiled entries in this executable/device context.
Function values are valid for the loaded device image and its lifetime; this probe does not qualify
multiple devices, contexts, or architectures. A `__global__` entry is not used or dynamically
launched. Runtime module loading and PTX JIT remain out of scope. Compile-time dispatch tables remain
a fallback if production entry registration cannot be safely bound to a Runtime/device context.

## Experiment and argument ABI

The isolated target is under `tests/kernel_api/resident_probe/`:

- `probe_client.cu` defines independent scale and quantized bodies in a client CUDA archive.
- `probe_dispatcher.cu` is a separate CUDA archive containing a cooperative persistent probe.
- `probe_main.cpp` links those archives and the production `cudmgkrnl_runtime` static archive,
  publishes commands through mapped pinned host memory, waits on the device completion counter,
  and checks CPU reference outputs.
- `probe_abi.hpp` contains an experiment-only ring and ABI. Runtime `BufferHandle`s do not cross it.

The payload is a fixed 128-byte array aligned to 16 bytes. Typed trivially-copyable structs are
copied into it with host `memcpy` and reconstructed by the device bodies. Tested layouts are:

| Body | Packed arguments | Size/alignment | Work sizes |
|---|---|---:|---:|
| Scale | input pointer, output pointer, `float scale`, `float bias` | 24 / 8 | 1003, 259, 511 |
| Quantized | seven distinct input pointers, output pointer, `double gain`, `int32 offset`, `uint32 tag` | 80 / 16 | 777, 1301 |

The second body uses eight logical buffer addresses and two non-default scalars. For each command,
the host staging object is overwritten after its bytes are copied into the mapped command slot. The
device result therefore depends on the published slot, not the lifetime of the host argument object.
The ring has capacity one; its command slot is not reused until the prior ticket is completed.
The test pauses dispatch after ticket selection and starts a second publisher. It verifies the
second publication remains blocked and the command slot unchanged until the first ticket retires.

The probe intentionally does not implement Runtime allocation validation, binding access policy,
EBU pinning, or production handle-to-device-pointer resolution. In the probe, device pointers are
prepared directly before the dispatcher is launched. Those are mandatory production integration
responsibilities, not properties inferred from this experiment.

## Cooperative behavior observed

The dispatcher probe uses 128 physical threads per CTA, `cooperative_groups::this_grid().sync()`,
system-scope acquire/release atomics, leader ticket selection, an empty-selection acknowledgement,
a work-completion grid barrier before completion publication, and a final retirement rendezvous.
Body calls are independent striped logical indices. The bodies use no barrier, shared memory, or
collective operation.

The test exercised one and four CTAs, idle-to-active publication, multiple alternating body
commands, repeated slot reuse, host-observed completion, and orderly stop/retirement. The separate
backpressure case used two CTAs. CPU oracle checks passed for each output. This qualifies those
behaviors for the probe protocol and tested device; it does not prove the production dispatcher's
generic-call behavior, every CTA schedule, or arbitrary user body termination.

## Build topology and environment

Environment: CUDA Toolkit/NVCC 13.4.92, CMake 4.2.3, GNU C++ 15.2, NVIDIA GeForce RTX 3070,
compute capability 8.6 (`sm_86`), Linux. The build directory was
`build/kernel-api-pass04-debug`, with `CUDMGKRNL_CUDA_ARCHITECTURES=86` and `BUILD_TESTING=ON`.

The dispatcher and client static libraries both use:

```cmake
CUDA_SEPARABLE_COMPILATION ON
CUDA_RESOLVE_DEVICE_SYMBOLS OFF
CUDA_ARCHITECTURES "${CUDMGKRNL_CUDA_ARCHITECTURES}"
```

The final CUDA-aware executable links the actual `cudmgkrnl_runtime` static archive, both probe
archives, and CUDA Runtime. It has `CUDA_SEPARABLE_COMPILATION ON` and
`CUDA_RESOLVE_DEVICE_SYMBOLS ON`. The verbose build generated and invoked NVCC's final
`-shared -dlink` step with the production Runtime archive and both probe archives in the device-link
inputs, then linked the generated device-link object into the host executable. This demonstrates the
difference between host archive inclusion and final CUDA device symbol resolution. Production
Runtime target properties were not changed.

Reproduction commands:

```sh
/usr/bin/cmake -S . -B build/kernel-api-pass04-debug \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 \
  -DBUILD_TESTING=ON
/usr/bin/cmake --build build/kernel-api-pass04-debug -j 4
/usr/bin/ctest --test-dir build/kernel-api-pass04-debug --output-on-failure -j 1
```

`CUDA_SEPARABLE_COMPILATION` is needed on CUDA-bearing archives so relocatable device code is
retained. Device symbol resolution is deferred from archives to the final CUDA-aware executable.
The tested pointer representations have `sizeof(DeviceEntry) == sizeof(void*)` and fit the asserted
alignment; these compile-time facts are not a cross-architecture ABI guarantee.

## Validation

The complete configured CTest run passed **18/18** tests, including mapping, reduction, runtime
host/GPU, public kernel API, admission-fault, smoke/E2E, and the resident probe. The three resident
sanitizer tests all passed:

- `cudmgkrnl_kernel_api_resident_memcheck`
- `cudmgkrnl_kernel_api_resident_racecheck`
- `cudmgkrnl_kernel_api_resident_synccheck`

The existing public Kernel API Memcheck/Racecheck/Synccheck tests also passed. CUDA tests use the
existing `cudmgkrnl_cuda_device` resource lock and `RUN_SERIAL` property. No qualification beyond
these test names/configuration is implied.

An earlier probe revision allocated device buffers after starting the cooperative resident kernel;
Memcheck reported invalid accesses in that experiment. Moving all device and mapped allocations
before cooperative launch, matching the Runtime epoch's resource-existence ordering, removed those
reports. The final run above is the passing run; the initial setup was corrected rather than
suppressed.

## Candidates and limitations

- **Device function pointers + RDC + final device link:** selected for Pass05 prototyping; the
  isolated acquisition, mapped transport, indirect call, payload reconstruction and final-link
  steps work on this setup.
- **Compile-time operation table/switch:** not selected because every new operation still needs
  central registration or generated code/build machinery.
- **Runtime module loading/JIT:** rejected; it adds module lifetime and dynamic code management
  beyond the current executable-local runtime.
- **Host function pointers / dynamic `__global__` launch:** invalid for this call path and not used.

Unresolved risks are production dispatcher integration, safe per-device entry registration, client
body compatibility with the exact device compilation flags, toolchain/architecture portability,
device code that does not terminate, and production payload publication integrated with Runtime
admission and recovery. The probe uses an experiment-specific command ABI and is not resident
submission support.

## PASS 05 boundary

PASS 05 should first add a compile-time-generated `__device__` wrapper for an already registered
Independent body, then test that wrapper at the production dispatch point under an isolated build
configuration. Only after the production dispatcher invocation is proven should the implementation
thread the entrypoint and bounded pack through Runtime's existing epoch admission, allocation
validation, unique-reference pinning, ring ticket, completion and recovery paths. Preserve built-in
operation cases and the `SumFloat` collective branch. The device entry must never publish completion
or release allocation ownership. Do not reuse the probe ABI as a production contract without a
separate alignment/layout and lifetime review.
