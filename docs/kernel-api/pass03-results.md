# Kernel API PASS 03 results

## Outcome

PASS 03 widens the existing Runtime submission reference array and the ordinary typed kernel API
from three to eight buffer bindings. It uses the same `SubmissionRecord`, Runtime mutex, allocation
slots, submission queue, stream, `SubmissionHandle`, completion observation and recovery path. No
second allocator, record pool, scheduler or completion tracker was added.

The persistent command ABI remains unchanged. `DeviceCommand`, its built-in operation enum/union,
ring ticket protocol and resident dispatcher branches were not changed. Generic resident execution is
not implemented or claimed.

## Public API and limits

The public API remains `mapping::make_kernel<Body>()`, `read<T>()`, `write<T>()`,
`read_write<T>()`, `scalar(value)`, and `Runtime::submit()`. The body must be stateless, declare
`IndependentContract`, and have a signature matching its typed bindings. The compiler rejects nine
logical buffer bindings, unsupported scalar/argument types, invalid access modes, invalid bodies,
and payloads larger than 128 bytes or aligned beyond 16 bytes.

The public Independent API requires at least one buffer binding. Scalar-only kernels are not
supported because this contract has no Runtime-owned output or other result channel. The internal
submission record can have zero references; its default empty state and zero-reference reuse are
covered by the host test.

Example body with eight logical bindings (seven inputs and one output):

```cpp
struct WeightedSum {
  using contract = cudmgkrnl::mapping::IndependentContract;
  __device__ void operator()(cudmgkrnl::mapping::IndependentContext i,
      const float* a, const float* b, const float* c, const float* d,
      const float* e, const float* f, const float* g, float* out,
      float factor) const {
    const auto n = i.global_index();
    out[n] = (a[n] + b[n] + c[n] + d[n] + e[n] + f[n] + g[n]) * factor;
  }
};

auto submission = runtime.submit(cudmgkrnl::mapping::make_kernel<WeightedSum>(),
    cudmgkrnl::mapping::LogicalGeometry{count, 41},
    cudmgkrnl::read<float>(a), cudmgkrnl::read<float>(b),
    cudmgkrnl::read<float>(c), cudmgkrnl::read<float>(d),
    cudmgkrnl::read<float>(e), cudmgkrnl::read<float>(f),
    cudmgkrnl::read<float>(g), cudmgkrnl::write<float>(out),
    cudmgkrnl::scalar(0.875F));
runtime.wait(submission);
```

The test client compiles a developer-defined eight-binding body from its CUDA translation unit and
checks irregular-size output against a CPU oracle. The ordinary launch adapter passes resolved
buffer pointers and scalar values as CUDA kernel parameters. The Runtime argument-binding metadata
is a separate bounded host tuple; it is not copied into the persistent command ring and is not a
resident ABI.

## Reference representation and memory

Before this pass `SubmissionRecord::references` was `std::array<BufferHandle, 3>`. It is now an
inline `std::array<BufferHandle, 8>` with an explicit count. A reference entry represents one
**distinct allocation handle** pinned by one submission. The public argument pack independently
limits **logical bindings** to eight before deduplication. Thus eight repeated reads are eight logical
bindings and one distinct reference; nine logical bindings remain invalid even if they all repeat
one handle. A distinct-allocation count can be from one through eight for a valid public kernel.

`BufferHandle` is 16 bytes and `sizeof(SubmissionRecord)` changed from 272 to 352 bytes in the
configured GNU C++20 build, a measured increase of 80 bytes per record. With the default 16 record
capacity this adds 1,280 bytes to the inline record pool. At the configured maximum capacity of 1,024
it adds 81,920 bytes. There is no per-binding heap allocation. The 128-byte argument payload and
16-byte maximum alignment are unchanged; binding metadata is not charged to the device argument
payload a second time.

Handles to subranges or separate handles aliasing the same allocation are not supported or
representable in the current public API. Repeated bindings refer to the exact same opaque handle.

## Admission, ownership and retirement

The generic bridge first validates the logical count and payload bounds, then validates every
binding's access mode, Runtime identity, slot, generation, live allocation state, byte extent, and
alias rules under the Runtime mutex. Any repeated binding is checked against the full earlier
binding list; an alias is rejected if either access is write-capable. Repeated read-only handles
resolve to the same pointer.

After validation, Runtime deduplicates by slot and generation, checks every distinct allocation's
in-flight counter for overflow, obtains the existing reusable submission record, and acquires each
pin. The record's count tracks the acquired prefix. If acquisition or bounded queue insertion throws,
the catch path calls Runtime's existing `release_references()` for exactly that prefix, marks the
record Cancelled, and rethrows before launch. A test-only checkpoint throws after the first pin to
exercise partial acquisition rollback; the test then releases all three attempted buffers
successfully. Invalid eighth bindings and queue-capacity rejection are also tested before work can be
accepted.

On successful admission, the record retains one reference per distinct allocation. A successful
launch does not release the references. The existing `wait()`/`synchronize()` confirmation settles
the record and releases each recorded reference once. Launch/query/synchronization failures continue
through Runtime's existing failed/unresolved state and recovery machinery; uncertain work retains
its references. `release()` rejects an in-flight allocation and succeeds after confirmed completion.
No generic-kernel path changes the interpretation of unresolved completion.

Built-in submission paths still use the same record. Their device code and persistent command
construction remain unchanged. AddFloat now records and pins its shared input only once when both
read inputs name the same handle; its output alias restrictions and result remain unchanged. Mapped
SAXPY's allowed exact in-place case remains one reference; SumFloat retains its existing two-reference
contract.

## Validation evidence

Exact build configuration:

```sh
/usr/bin/cmake -S . -B build/kernel-api-pass03-debug \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
/usr/bin/cmake --build build/kernel-api-pass03-debug -j 4
/usr/bin/ctest --test-dir build/kernel-api-pass03-debug --output-on-failure -j 1
```

Environment: NVIDIA GeForce RTX 3070 (sm_86), CUDA Toolkit/NVCC 13.4.92, GNU C++ 15.2.0,
CMake 4.2.3, Linux. The full configured build completed. All 14 configured CTest cases passed,
including the existing mapping, reduction, Runtime, lifecycle/recovery, smoke and E2E smoke tests;
registered-kernel admission rollback; and the focused Memcheck, Racecheck and Synccheck tests. CTest
ran with `-j 1`, and every GPU test (including sanitizer runs) uses the existing
`cudmgkrnl_cuda_device` resource lock and `RUN_SERIAL` property.

The focused developer-kernel GPU test covered one, three, four, five and eight logical buffer
bindings, with irregular work counts, CPU oracles, typed scalar values, repeated same-handle reads,
release rejection while pending, successful release after wait, and repeated record reuse. Five and
eight-binding tests used distinct allocations; the eight-binding body had seven inputs and one
output. The test also checked nine-binding compile-time rejection, stale/foreign/released handles,
undersized allocations, write-alias rejection, invalid-eighth-binding rejection, geometry validation,
and overflow-safe extent calculation. The existing built-in AddFloat path was exercised with the
same Runtime handle for both read inputs.

The admission fault target injected a throw immediately after acquiring the first of three distinct
references. Runtime released the acquired prefix and accepted no work; all attempted allocations
were subsequently releasable. The record host test covered an empty record, eight-slot inline
capacity and record reuse with generation advancement.

Sanitizer results for the focused developer-kernel test, executed as serialized CTest cases:

- Memcheck: passed, 0 errors.
- Racecheck: passed, 0 hazards, 0 errors, 0 warnings.
- Synccheck: passed, 0 errors. The Independent bodies expose no synchronization primitives; this
  is a clean check, not evidence for collective behavior.

No test was skipped or failed in the 14-test configured CTest run. This is not a claim that every
E2E scenario, every CUDA architecture, or hardware fault mode was qualified.

## Known limitations and PASS 04 readiness

- Registered kernels still execute through ordinary CUDA only; submission while the resident
  dispatcher is active remains rejected.
- Independent kernels must bind at least one Runtime-owned buffer. Zero-reference submission record
  state is supported internally; zero-buffer public kernels are not.
- Maximum logical bindings and maximum distinct references are both eight. Argument payload remains
  at most 128 bytes and alignment at most 16 bytes.
- Write aliases are rejected; multiple read-only bindings to the same handle are allowed and deduped.
- Device-side indexing and memory safety beyond Runtime binding validation remain developer
  responsibilities. Blocks, barriers, shared memory, collectives and grid synchronization remain
  unsupported.
- CUDA asynchronous faults, physical device loss, and failed recovery synchronization were not
  newly injected through the generic kernel adapter. Existing Runtime recovery and fault tests passed;
  this pass relies on their shared record-retirement authority.

PASS 03 is qualified for the tested ordinary CUDA path on the RTX 3070 configuration. PASS 04 can
start with the isolated resident device-entrypoint and device-link feasibility experiment described
in the implementation plan. It must continue to use the same eight-reference record and must not
reinterpret the ordinary argument tuple as a mapped resident command payload.
