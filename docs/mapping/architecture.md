# Mapping architecture

The public language contracts live under `include/cudmgkrnl/mapping/`; `workload.hpp` adds the typed
Runtime descriptor and includes `runtime.hpp`. `runtime.hpp` itself forward-declares the descriptor
so existing Runtime-only consumers do not pull in the mapping headers. `Runtime` remains the sole
owner of stream, pool, handles, admission, submission records, epochs, completion observation, and
recovery.

`MappedWorkloadDescriptor` identifies one fixed operation, Independent scope, input/output
`BufferHandle`s, logical geometry, and typed scalar fields. SAXPY reads `input`, reads and writes
`output`, and accepts exact in-place aliasing. Clamped affine reads `input`, writes `output`, and
rejects aliasing. Irrelevant scalar fields are ignored; the operation selects the schema. The
runtime rejects non-finite scalar arguments and inverted clamp bounds, as well as unsupported
scope/identity/geometry and invalid handles or byte ranges.

After validating all handles while holding the Runtime mutex, the Runtime resolves allocations,
reserves an existing bounded submission record, pins each unique allocation, and builds an internal
device command. It sends that command either to the ordinary mapped CUDA launch wrapper or into the
same active epoch ring used by legacy AddFloat. Mapped submissions use existing `SubmissionHandle`,
`status()`, `wait()`, epoch counters, and queue capacity. The caller never supplies or receives a
device pointer.

`src/cuda/persistent_dispatcher.hpp` now holds the tagged command protocol. Device operation bodies
are in `src/cuda/mapped_operations.cuh`; the ordinary mapped wrapper is in `src/cuda/kernels.cu`;
the resident dispatcher selects the same body after taking its command copy. `src/mapping` remains
the PASS 01 isolated raw-pointer experiment for low-level compatibility checks; it is not used by
Runtime and is still explicitly experimental.

The operation set is statically linked: AddFloat, SAXPY, and clamped affine. Registering another
operation requires adding a stable `DeviceOperation`, a typed payload member, public validation and
binding, a shared device body, and a dispatch case. No dynamic registration or binary adaptation is
provided.

The ring protocol changed from a 32-byte AddFloat-only command (`3 x device pointer + uint64 count`)
to a 48-byte tagged command (`uint32 operation + uint32 logical block size + uint64 count + 32-byte
argument union`). The union is 32 bytes because clamped affine carries two pointers and four
scalars; AddFloat and SAXPY use smaller members. `DeviceCommand` has alignment 8 and asserted field
offsets/size in the shared header. This is an internal protocol revision, not byte-for-byte ABI
preservation. The ring remains 49,216 bytes in both production and test builds (32,832 bytes before
this revision); its command array begins at offset 24 in production and offset 48 in test builds,
as asserted alongside the full command type. Ring capacity, mapped allocation owner, publication
counters, completion tickets, atomic ordering, and test-only layout distinction remain under the
existing Runtime lifecycle.

See [execution model](execution-model.md) for the work mapping and [PASS 02 results](pass02-results.md)
for evidence and limitations.
