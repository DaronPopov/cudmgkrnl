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

The independent mapped operation set is statically linked: SAXPY and clamped affine. AddFloat is
the legacy elementwise Runtime operation. PASS 09 adds SumFloat as a separate collective reduction
descriptor and device command; it does not claim IndependentContext semantics. Its fixed bounded
double partial array is owned by the existing persistent command ring. See the
[PASS 09 contract](pass09-reduction-contract.md) and [design](pass09-reduction-design.md).
Registering another
operation requires adding a stable `DeviceOperation`, a typed payload member, public validation and
binding, a shared device body, and a dispatch case. No dynamic registration or binary adaptation is
provided.

The MAPPER PASS 02 ring protocol changed from a 32-byte AddFloat-only command (`3 x device pointer
+ uint64 count`) to a 48-byte tagged command (`uint32 operation + uint32 logical block size + uint64
count + 32-byte argument union`). The union is 32 bytes because clamped affine carries two pointers
and four scalars; AddFloat and SAXPY use smaller members. `DeviceCommand` remains 48 bytes and
8-byte aligned in PASS 03. The ring now adds a 32-bit idle backoff setting and two 32-bit grid
dispatch fields before the command array. Production command-array offset is 32 bytes. PASS 09 adds
1024 double CTA partial slots after the command array, making the production ring 57,408 bytes.
Test builds add four CTA-delay fields: command-array offset becomes 72 bytes and the ring remains
below the 180,000-byte compile-time bound. Before PASS 03,
production/test command-array offsets were 24/48 bytes and both ring sizes were 49,216 bytes. This
is another internal protocol revision; it is not byte-for-byte ABI preservation. Shared host/device
layout assertions cover field offsets, command size/alignment, and both production/test ring sizes.

The resident grid size is an experimental Runtime setting, `RuntimeConfig::persistent_worker_ctas`,
bounded from 1 through 1024, with default 1. The selected device must support cooperative launch;
the CUDA launcher queries active blocks per SM for the dispatcher, checks the requested grid against
the device residency bound, and launches the grid with `cudaLaunchCooperativeKernel`. Unsupported or
too-large configurations fail explicitly. The grid leader selects exactly one ticket, then
cooperative grid barriers publish that decision, wait for every CTA's independent work, publish
completion, and keep all CTAs from entering the next command early. Logical work is striped over
`gridDim.x * blockDim.x`. No custom global spin barrier is used.

`RuntimeConfig::persistent_idle_sleep_cycles` bounds device idle backoff at 1,048,576 cycles and
defaults to 1000. Zero disables the deliberate device sleep. The existing host wait remains a
50-microsecond sleep policy. Both are waiting policies, not synchronization primitives. Ticket
atomics and grid synchronization provide ordering. See the [PASS 03 synchronization audit](pass03-synchronization-audit.md)
and [performance report](pass03-performance.md) for evidence and the decision to leave host polling
unchanged.

PASS 04 audited the per-command and idle-loop grid rendezvous without changing the protocol. Its
[scheduling analysis](pass04-scheduling-analysis.md) identifies barrier fusion as an unmeasured
candidate; the [performance report](pass04-performance.md) explains why the contested GPU prevented
requalification or a performance claim.

See [execution model](execution-model.md) for logical work mapping, [PASS 02 results](pass02-results.md)
for Runtime integration history, and [PASS 03 results](pass03-results.md) plus the
[synchronization audit](pass03-synchronization-audit.md) for cooperative worker guarantees and
limits.
