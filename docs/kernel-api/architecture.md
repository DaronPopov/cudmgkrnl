# Programmable kernel API architecture

## Status and source of truth

This document records the programmable kernel architecture and current implementation. PASS 02
implements compile-time registered Independent kernels through ordinary CUDA execution. PASS 03
widened registered-kernel bindings and submission references to eight. PASS 05 adds registered
Independent device calls to the production persistent dispatcher through its existing epoch, ring,
completion and recovery lifecycle. See [PASS 05 results](pass05-results.md) for qualification limits.
PASS 06 adds a minimal installed CMake package and a separately configured external consumer. See
[PASS 06 results](pass06-results.md) for that qualification. The current source is authoritative
where design and implementation differ.

The source map below is sufficient to understand this design without earlier phase reports:

| Concern | Current source |
|---|---|
| Public handles, descriptors, Runtime and epochs | `include/cudmgkrnl/runtime.hpp` |
| Public typed kernel API and ordinary adapter templates | `include/cudmgkrnl/kernel.hpp` |
| Mapping geometry, contexts and scope contracts | `include/cudmgkrnl/mapping/{geometry,context,contract,kernel,workload,reduction}.hpp` |
| Lifecycle, admission, validation, pinning, completion and recovery | `src/runtime/runtime.cpp` |
| Bounded submission identities | `src/execution/submission_records.{hpp,cpp}` |
| Pool-backed allocation owner | `src/memory/device_allocation.{hpp,cpp}` |
| Current device command ABI and persistent ring | `src/cuda/persistent_dispatcher.hpp` |
| Built-in device operation switch and bodies | `src/cuda/mapped_operations.cuh` |
| Ordinary CUDA kernel launches | `src/cuda/kernels.cu` |
| Cooperative resident dispatcher and collective reduction | `src/cuda/persistent_dispatcher.cu`, `src/cuda/reduction.cuh` |
| Raw-pointer mapping experiment | `src/mapping/experimental_dispatch.{hpp,cu}`, `tests/mapping/mapping_gpu_tests.cu` |
| CUDA build and test targets | `CMakeLists.txt`, `CMakePresets.json`, `tests/CMakeLists.txt`, `docs/testing.md` |

`docs/architecture.md` is the current architecture overview. Some of its linked historical reports
are absent in this checkout; this design relies on the source and the current overview, not on those
reports.

## Current path and ownership boundary

`Runtime::start()` selects the configured device, creates one nonblocking stream and a device-local
CUDA memory pool, then admits operations. `allocate()` creates and registers a pool allocation before
returning an opaque `BufferHandle` containing runtime identity, slot and generation. Host upload and
download resolve the handle inside Runtime and use the owned stream. Public APIs do not return device
pointers or the stream.

For ordinary submissions, `Runtime::submit` validates the descriptor, checks handle owner/generation,
buffer size, aliases, operation shape and queue capacity under the Runtime mutex. It resolves the
owned allocation addresses, increments per-allocation in-flight references, creates a bounded
submission record, and enqueues a kernel on the owned stream. A successful launch is not observed
completion: `wait()`/`synchronize()` confirm stream completion before records settle and references
are released. A CUDA failure leaves work failed or unconfirmed; it is not silently reported as
success.

For resident submissions, `begin_epoch()` allocates a mapped pinned `PersistentCommandRing`, gets
its device mapping, and launches one cooperative grid on the Runtime stream. Submission validates
the same runtime-owned handles, pins their allocations, writes a command into the bounded ring and
publishes a release-ordered ticket. The device leader broadcasts each ticket through grid barriers;
all resident CTAs execute the command and rendezvous before the leader publishes completion. Host
`wait()` observes completed tickets. Drain publishes stop, waits for kernel exit and stream
synchronization, verifies all published commands settled, and only then frees the mapped ring and
retires the epoch. On uncertain exit, GPU-visible resources stay retained for recovery.

The persistent command ring contains `DeviceCommand { operation, logical_block_size,
element_count, union arguments }`. Its built-in operation identities and argument members remain,
and a `RegisteredIndependent` member carries a device entrypoint plus a fixed 128-byte,
16-byte-aligned payload. The command size is 160 bytes. The ring itself is mapped pinned host
storage, not the CUDA pool. Pool allocations remain live and pinned through the existing completion
boundary.

## Actual generic seams and operation coupling

The `mapping` headers already describe a body type and execution scope: `MappedKernel<Body, Scope>`,
`IndependentContext`, `BlockContext` and `PersistentCompatible`. They are compile-time declarations,
not an extensible Runtime registration or submission facility. The current `MappedWorkloadDescriptor`
still has `Operation::{Saxpy,ClampedAffine}` and a fixed set of fields. Its runtime submit path
validates those identities and builds a specific `DeviceCommand`.

The isolated `mapping::experimental` path accepts a raw-pointer `Command` and has separate switches
in the ordinary and one-CTA resident kernels. It validates null pointers and geometry, but has no
Runtime identity, generation checks, access declaration, buffer pinning, bounded Runtime submission
record or epoch completion protocol. It demonstrates shared body logic and two launch adapters; it
does not supply the public API or the existing persistent dispatcher.

Operation-specific coupling in the production path is present in:

1. `runtime.hpp`: `WorkloadOperation`, `WorkloadDescriptor`, and overloads for mapped workloads and
   `SumFloatDescriptor`.
2. `runtime.cpp`: per-operation shape/access/alias validation, resolved-pointer packing, and separate
   submission implementations.
3. `persistent_dispatcher.hpp`: built-in `DeviceOperation` values and argument structures remain;
   a bounded `RegisteredIndependent` entry/payload member is now the generic extension point.
4. `mapped_operations.cuh`: built-in `switch` and body invocation for AddFloat, SAXPY and
   ClampedAffine; the generic resident entry is called for `RegisteredIndependent`.
5. `persistent_dispatcher.cu`: a separate SumFloat branch with CTA partials and grid-wide
   synchronization, plus SAXPY-specific test observation code; generic Independent calls remain in
   the existing non-collective loop and shared completion barriers.
6. `kernels.cu`: ordinary mapped kernel launches the central device switch; AddFloat and SumFloat
   have separate launch functions.
7. `SubmissionRecord`: separate built-in descriptor storage and a fixed eight-handle reference
   array shared by all submission paths.

The queue, submission identity, epoch, completion observation, recovery and allocation pinning remain
operation-independent in responsibility. Built-ins retain their fixed descriptors and ABI; registered
Independent commands carry a bounded type-erased device entry and payload through the same record,
ring and lifetime path.

## Implemented authoring model and API

Use a compile-time kernel body plus typed buffer/scalar bindings. A developer writes one ordinary
CUDA C++ device-callable functor, with no host/device byte serialization code:

```cpp
struct Scale {
  using contract = cudmgkrnl::mapping::IndependentContract;

  __device__ void operator()(cudmgkrnl::mapping::IndependentContext i,
                             const float* input, float* output, float factor) const {
    const auto n = i.global_index();
    output[n] = input[n] * factor;
  }
};

auto scale = cudmgkrnl::mapping::make_kernel<Scale>();
auto submission = runtime.submit(
    scale, cudmgkrnl::mapping::LogicalGeometry{count, 128},
    cudmgkrnl::read<float>(input), cudmgkrnl::write<float>(output),
    cudmgkrnl::scalar(0.5F));
runtime.wait(submission);
```

`make_kernel<Body>()` returns a compile-time descriptor. `read<T>`, `write<T>` and `read_write<T>` are host-side
bindings containing only a `BufferHandle` and access intent. `scalar(value)` marks a by-value scalar.
The body signature is checked against the binding pack during NVCC compilation. The body type is
stateless and trivially copyable; all invocation state arrives through typed arguments. Body and
submission templates are instantiated in a CUDA-compiled client translation unit, or in a registered
`.cu` unit linked into the executable.

`Runtime::submit` remains the only admission authority. Its template front end passes bounded
binding metadata, a call-local typed argument tuple and the generated launcher to a private Runtime
submission bridge. The bridge enumerates binding metadata, resolves and validates handles, checks
all requested byte extents,
deduplicates repeated handles for pin accounting, applies queue and epoch admission, pins each
unique allocation, and invokes the generated execution adapter while holding the existing
serialization boundary. The host user never receives a device pointer. The device body receives
resolved pointers only as individual typed kernel parameters.

PASS 03 supports at most 8 logical buffer bindings and 8 distinct allocation references in a
submission record. Repeated read-only handles count as multiple logical bindings, but resolve to one
distinct handle and hold exactly one submission-level in-flight reference. The limit applies to
logical bindings before deduplication, so aliases cannot be used to exceed eight. Runtime checks the
128-byte argument payload and 16-byte alignment limits at compile time and again at the bridge. The
internal reference list is inline; increasing its capacity does not allocate per binding.
The public Independent contract continues to require at least one buffer binding: a scalar-only body
has no Runtime-owned output or observable result under this contract. Submission records themselves
allow zero held references. Buffer handles currently identify whole allocations, so separate handles
that alias one allocation are not representable; repeated logical references use the same handle.

The generated device parameter list contains only resolved device pointers and by-value scalar
fields. They are passed as individual CUDA kernel parameters, not serialized from the host binding
tuple. A compile-time layout calculation bounds their aggregate parameter size to 128 bytes and
their maximum alignment to 16. The initial API accepts arithmetic scalar types up to 64 bits, not
host references, strings, owning objects, host pointers or arbitrary nested pointers. Buffer
pointers are generated from validated bindings, never supplied as pointer-valued scalar arguments.
CUDA copies ordinary launch parameter values during the launch call. Resident parameters are packed
into the mapped command before ticket publication and retained until safe ring-slot reuse.

## Registration and dispatch

Registration is static and executable-local: the body type is compiled into adapters in the CUDA
client translation unit. `mapping::make_kernel<Body>()` returns a descriptor with compile-time scope
metadata. `Runtime::register_kernel(descriptor, typed_arguments...)` resolves the generated
`__device__` entrypoint with `cudaMemcpyFromSymbol` while the Runtime has selected its configured
device and the persistent dispatcher is stopped. The Runtime stores that device-specific entry under
a compile-time type key in a fixed 64-entry per-Runtime registration table. A resident `submit`
requires the same descriptor and argument types to have been registered before epoch activation.
Registration never accepts a function address from the caller. The ordinary host launcher thunk and
device body are instantiated in the `.cu` unit; no runtime module loader, mutable built-in operation
enum, plugin discovery service or second scheduler is added. Registration does not admit buffers or
work. The typed arguments passed to registration are type witnesses only; their values, including
buffer handles, are not retained or validated. Every actual binding is validated during submission.

Resident use prepares the same typed specialization before beginning an epoch:

```cpp
auto scale = cudmgkrnl::mapping::make_kernel<Scale>();
runtime.register_kernel(scale, cudmgkrnl::read<float>(input),
                        cudmgkrnl::write<float>(output), cudmgkrnl::scalar(0.5F));
auto epoch = runtime.begin_epoch();
auto submitted = runtime.submit(scale, geometry, cudmgkrnl::read<float>(input),
                                cudmgkrnl::write<float>(output), cudmgkrnl::scalar(0.5F));
runtime.wait(submitted);
runtime.drain_epoch(epoch);
```

The argument *types* identify the registered entry; registration values are not retained as command
arguments. Submission copies the current scalar values and Runtime-resolved device pointers into the
bounded command payload.

The ordinary adapter is a templated `__global__` wrapper compiled for the body. It uses the Runtime
stream supplied internally, launches a bounded grid, checks each physical index against
`work_items`, constructs `IndependentContext`, and calls the body. This host-callable launcher
thunk can be passed through the private submission bridge; it is not a CUDA device function pointer.

The resident adapter is a `__device__` callable entrypoint, not a `__global__` kernel. The production
dispatcher makes an indirect device call: a command carries a registered entrypoint plus the
generic packed arguments; each CTA invokes that entry for its striped logical indices. The
dispatcher uses its existing leader/ticket selection, empty-ticket acknowledgement, grid rendezvous,
completion publication and retirement barriers. The generic call is inside the Independent branch;
SumFloat retains its separate collective branch. Pass04 qualified pointer transport in a probe;
Pass05 integrates and tests the production dispatcher. See [feasibility](feasibility.md),
[PASS 04 results](pass04-results.md), and [PASS 05 results](pass05-results.md).

The Runtime is the only scheduler and completion authority. Each accepted command still consumes
one bounded submission record, one ring ticket and the existing allocation pins. The device entry
does not publish completion or release ownership itself.

## First execution and synchronization contract

The first public contract is `Independent`: the body is called once for every logical index in
`[0, work_items)`, with no ordering between calls. Out-of-range indices are never invoked.
`LogicalGeometry::logical_block_size` keeps its current meaning in `IndependentContext`:
`thread_index = index % logical_block_size`, `block_index = index / logical_block_size`.
It describes logical grouping only; it is not the physical CUDA block size.

The first physical launch uses 128 threads per block, matching the current mapped launcher and
resident dispatcher. Ordinary execution covers the domain with a grid. Resident execution stripes
it with `gridDim.x * blockDim.x` and lets each resident thread visit successive indices. CTA count
for resident work remains the already configured, occupancy-checked cooperative grid. The body is
called in the same logical-index order per thread in either adapter, but cross-thread ordering is
unspecified; algorithms must not rely on which thread/CTA owns an index.

Independent bodies may not use block or grid barriers, shared memory, cooperative groups, or
cross-invocation synchronization. They may not return early in a way that strands a collective
because this class has no collectives. There is no promised block mapping, warp layout, lane identity,
or shared-memory allocation. `BlockContext` and `ExecutionScope::Block` are not exposed in version
one. `SumFloat` remains its existing explicit collective operation; its reduction algorithm is not
generalized by this API.

The scope trait is a compile-time declaration and API contract, not a sandbox: CUDA C++ cannot stop a
body from calling an unsupported intrinsic or accessing memory outside its declared bindings. The
author remains responsible for device-side indexing and for race-free semantics. Runtime enforces
ownership, bounds metadata and lifetime, not arbitrary kernel memory safety.

## EBU, access, lifetime and aliasing

Every device-visible buffer parameter originates in `BufferHandle`. Runtime validates runtime
identity, slot, generation, live allocation state and minimum byte extent before resolving its
pointer. Each distinct bound handle is pinned before dispatch and remains pinned through ordinary
stream completion or persistent ticket observation. Failed waits and unresolved dispatcher exit
retain the pins. `release()` continues to reject buffers with outstanding submissions. The
allocation pool, stream, submission records and epochs remain under the existing Runtime authority.

Admission validates the full logical binding list, including owner, generation, allocation state,
extent, access mode and alias policy, before acquiring pins. It prechecks every distinct pin counter
for overflow before incrementing any counter. Record setup and queue insertion share the Runtime
mutex; a queue insertion failure after pin acquisition uses the record's existing release routine to
roll back the acquired references and leaves the record Cancelled. Failures after launch continue to
retain references until the existing completion or recovery authority confirms retirement.

Bindings declare `Read`, `Write` or `ReadWrite` access. Access declarations support validation and
future diagnostics; they do not prove that the body honors its declared access. The Runtime rejects two
bindings to the same allocation if either binding is write-capable. Repeated read-only bindings are
allowed and resolve to the same device address while holding one in-flight reference. Disjoint
subranges and cross-handle alias analysis are out of scope initially. Scalar arguments reject C++
pointer types. Function-local/static CUDA globals and raw pointers obtained outside the binding API
remain outside Runtime ownership guarantees and are unsupported by the public contract.

## Ordinary and resident parity

One body and typed argument specialization compile an ordinary templated global-kernel adapter and
a resident device-callable entrypoint. The Runtime uses ordinary submission when no persistent epoch
is active. Resident use requires `register_kernel()` before `begin_epoch()` and then submits through
the same `Runtime::submit()` interface while the epoch is active. Registration is per Runtime and
per configured device; up to 64 specializations are retained for that Runtime's lifetime. The
Runtime lifecycle, built-in operations and SumFloat collective branch remain separate and unchanged.

## External CMake consumer contract

The installed package exports `cudmgkrnl::runtime`, its public include directory and the transitive
`CUDA::cudart` dependency. A client needs a CUDA-aware executable target containing its body
translation unit, `CUDA_SEPARABLE_COMPILATION ON`, `CUDA_RESOLVE_DEVICE_SYMBOLS ON`, and an explicit
`CUDA_ARCHITECTURES` value matching the installed Runtime's architecture. The final device link must
include the Runtime archive and client CUDA object. The standalone project in
`examples/kernel_api/` is the reproducible consumer reference; this build topology is qualified on
the toolchain and hardware listed in `pass06-results.md` only.

PASS 08 measures submission-call duration, per-handle host completion observation, and epoch
activation/drain with `steady_clock`. These values are host-observed intervals. The persistent
dispatcher spans multiple commands, so its kernel lifetime cannot represent individual command
execution time. PASS 09's opt-in diagnostic target samples selected dispatcher stages using
same-lane device `%globaltimer` reads and a fixed epoch ring; it does not add timestamps to the
normal runtime target. The device timer is target-specific and quantized on the qualified GPU,
and the leader-lane work sample is not whole-grid body completion. See [the PASS 08 measurement
methodology](performance/methodology.md) and [PASS 09 diagnostic boundaries](diagnostics/boundary-inventory.md).

## Explicitly unsupported in the first API

- Runtime compilation, PTX/JIT module loading, binary plugins and cross-process code registration.
- User `__global__` kernels as resident entries or nested kernel launches.
- Block/grid collectives, barriers, shared memory, dynamic shared memory and generalized reduction.
- Raw host device pointers, arbitrary pointer arguments, unmanaged allocation, and cross-Runtime
  buffer ownership.
- Unbounded argument payloads, unbounded binding counts, arbitrary C++ object serialization,
  exceptions/virtual dispatch in device bodies, and opaque host-owned argument lifetimes.
- Preemption, cancellation of executing device bodies, or any relaxation of uncertain-completion
  recovery.

## Sustained-execution qualification

`tests/kernel_api/stress/` contains a public-API stress client for ordinary and resident execution.
It uses a bounded Runtime queue and allocation set, waits on each accepted submission, drains every
epoch before reactivation, and compares outputs against host-computed oracles. The default fast CTest
crosses the 1024-slot active ring, runs mixed built-in and registered Independent work, churns
allocations, and checks sequential epochs. The opt-in extended profile targets at least 10,000
developer submissions per execution path and 1,000 sequential epochs; the duration-controlled soak
repeats bounded batches and reports host RSS and Runtime arena observations.

These tests exercise the existing submission records, ticket counters, ring, epoch and allocation
ownership authorities. They do not qualify numerical overflow of the `uint32_t` device ticket
counters, long-lived fleet reliability, other GPU architectures, or arbitrary client CUDA build
topologies. See [the PASS 07 inventory](pass07-stress-inventory.md) and
[PASS 07 results](pass07-results.md) for exact capacities, commands and tested evidence.

## Resident completion observation

`Runtime::wait()` schedules host observations using fixed 50 microsecond sleeps by default or the
opt-in adaptive cadence. Adaptive is the recommended choice when low host-observed latency for
short resident work is more important than host CPU consumption; it performs 64 immediate
re-observation opportunities and then bounded exponential sleeps. Fixed remains available as the
low-CPU compatibility default. Diagnostic predictive and disabled-control schedules are not
production policies.

Scheduling only determines when the host checks. `Impl::observe_persistent()` remains the single
completion verifier and retirement authority: it acquire-loads the system-scope completed
watermark, qualifies ticket/epoch/record generations, and then releases resources. Neither a
polling delay nor a timeout can establish completion. See [PASS 13 adaptive observation](pass13-adaptive-observation-architecture.md)
for measured tradeoffs and the default-policy decision.
