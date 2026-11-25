# cudmgkrnl architecture

`cudmgkrnl` is an experimental C++20/CUDA runtime organized around Existence Before Use (EBU).
Implemented behavior is distinguished from future intent below. The public C++ API retains the
`cudmgkrnl` include directory and namespace for compatibility with the implementation.

## Physical source organization

Since PASS 02, the public Runtime contract is in `include/cudmgkrnl/runtime.hpp`; the single
runtime coordinator implementation is `src/runtime/runtime.cpp`; bounded submission records and
epoch identity/history are represented by private helpers in `src/execution/`. The coordinator
retains lifecycle transitions, admission, completion observation, allocation-slot/pin authority,
CUDA ownership, and recovery. The pool allocation owner is in `src/memory/`; runtime CUDA kernels
plus the persistent dispatcher protocol/implementation are in `src/cuda/`. Test-only probe
kernels/headers and fault hooks live in `src/testing/` and are compiled only into
`cudmgkrnl_runtime_test`; the friend wrapper that reaches private `Runtime::Impl` is guarded in
`src/runtime/runtime.cpp`. The standalone CUDA smoke program lives in `examples/smoke/`; its legacy
`include/cudmgkrnl/smoke.hpp` remains a declaration-only compatibility header. Host and GPU test
translation units are under `tests/host/` and `tests/gpu/`; public E2E remains under `tests/e2e/`
and links to the production runtime. PASS 03 extracted only bounded bookkeeping; it did not split
the lifecycle coordinator or alter runtime ownership, synchronization, or dispatch.

Test process deadlines are supervisory containment bounds, not CUDA completion evidence. Runtime
drain and shutdown retain GPU-visible resources until stream retirement is confirmed; after a test
process timeout, this repository does not claim graceful CUDA cleanup. The test inventory and
current deadline tiers are documented in [testing](testing.md) and
[the PASS 05 process investigation](testing/pass05-process-investigation.md).

## Existence Before Use (EBU)

The fundamental rule is **use only where admitted**. For resource `r` and operation `op`:

```text
Use(op, r) => Exists(r) AND OwnerValid(r) AND Admitted(op, r) AND GenerationValid(r)
```

Existence means successful construction and registration. Ownership identifies the authoritative
lifecycle controller. Admission authorizes a particular use; it does not mean that already-running
GPU work can be preempted. Revocation prevents new admitted work, while retirement waits until
outstanding asynchronous work is drained or safely fenced before releasing its resource.

### Implemented in PASS 01

`Runtime` owns one nonblocking CUDA stream. Construction alone does not admit operations. `start()`
validates and selects the configured device, creates the stream, then marks the runtime Running.
Synchronization and the internal test launch require Running. `shutdown()` revokes admission,
selects the configured device again, drains the stream, and releases it. It does not reset the CUDA
device. Restart after shutdown is rejected. Explicit shutdown reports CUDA errors and retains a
stream whose drain or release failed so cleanup can be retried; destruction is nonthrowing and
reports cleanup errors to stderr.

The runtime owns the stream and does not expose it through its public API. A successful GPU test
demonstrates actual device execution; a skipped test does not.

### Implemented in PASS 02: owned buffers

`Runtime::allocate(bytes)` creates a nonzero, runtime-owned allocation. The current storage backing
is the CUDA memory pool described in PASS 03. A public
`BufferHandle` is a non-owning identity token containing a slot, a 32-bit generation, and a
process-local 64-bit runtime identity; it never contains or exposes a device pointer. Each runtime
gets a monotonically assigned identity, so equal slot/generation pairs from different runtimes are
rejected. Identity exhaustion rejects construction rather than wrapping to an earlier identity.
Within one runtime, release advances the slot generation before reuse. A slot at generation
`UINT32_MAX` is permanently retired instead of wrapping. Default handles have generation zero and
are invalid.

The registry tracks each live allocation, size, device, generation, and lifecycle status. Allocation
existence means the allocation was created and registered. Runtime admission is separate: memory,
transfer, dispatch, and release operations require the owning runtime to be Running, and persistent
mode adds the epoch admission restrictions described below. Current authorization is scoped to
that runtime. Handles are checked for runtime identity, slot, generation, and live status before
use.

Upload and download are synchronous host transfers when the dispatcher is inactive. Transfers
reject null host addresses for nonzero byte counts and sizes larger than the allocation. The
internal GPU integration probe takes handles and resolves pointers only while holding the runtime
lock. The public API does not expose the runtime stream or unrestricted device pointers. Runtime
operations serialize against shutdown. Release and shutdown use stream-ordered pool reclamation as
described in PASS 03. The owning allocation wrapper is noncopyable; explicit cleanup reports CUDA
failures and retains resources for retry, while destructor cleanup reports failures because it
cannot throw. Conservative stream drains can stall unrelated work on that stream.

Zero-byte allocations are rejected. No device reset is performed. PASS 03 supersedes PASS 02's
direct `cudaMalloc`/`cudaFree` backing with the pool described below.

### Implemented in PASS 03: CUDA memory pool arena

PASS 03 replaces the direct allocation path with exactly one runtime-owned CUDA memory pool. Startup
checks `cudaDevAttrMemoryPoolsSupported`, creates the nonblocking runtime stream and a device-local
pool, and configures `cudaMemPoolAttrReleaseThreshold`. The pool exists only after creation and
remains alive until shutdown has drained and released its allocations. Individual buffer release
does not destroy the pool.

`ArenaConfig::budget_bytes` is a logical limit on live requested bytes; zero means unlimited. It
does not reserve VRAM or cap the pool's physical reservation. A finite budget requires
`release_threshold_bytes <= budget_bytes` as a configuration consistency rule. The release threshold
controls how much unused pool memory CUDA may retain; it is not the allocation budget or a hard cap.
The default threshold is zero. Startup does not preallocate device memory. Allocation accounting
checks overflow before comparing against the budget.

Each allocation uses `cudaMallocFromPoolAsync` on the runtime stream and waits for that stream before
returning a usable handle. Release first drains prior stream work, then enqueues `cudaFreeAsync` on
that stream and retires the handle from admission immediately. Its slot generation advances only
after a later stream drain confirms reclamation; a subsequent pool allocation is ordered after the
free and drained before its handle is returned. Thus a pending free cannot be used or recycled early.
Synchronous host transfers drain the stream before copying. Shutdown revokes admission, drains the
stream, enqueues frees for all remaining pool allocations, drains those frees, destroys the pool,
then destroys the stream. Failed cleanup remains represented for retry and is reported; destructor
cleanup reports errors because it cannot throw.

`Runtime::arena_stats()` reports CUDA's reserved and used current/high-watermark pool attributes
separately from logical live bytes, budget, and allocation count. CUDA counters may lag stream work
that has been queued but not yet drained; logical accounting tracks admission and retirement.
Conservative drains can stall unrelated work on the runtime stream.

The arena uses CUDA's allocator and reuse behavior directly. No free-list, buddy allocator, TLSF,
or manual suballocation is implemented. The pool remains owned by the runtime and can outlive
individual buffers, so the same allocation can remain live across sequential execution epochs.
Multiple pools and cross-runtime allocation ownership remain planned.

### Future design requirements

Physical ownership and execution authority remain separate: the runtime retains allocations
while one active epoch at a time has authority to submit persistent work against them. Allocation
identity and epoch admission identity are separate. The epoch controller revokes new submissions
and confirms cooperative drain before retiring authority. Host admission alone cannot preempt device
code already running, and C++ types cannot enforce access once arbitrary CUDA device code has been
launched. The registry remains specific to one runtime and does not implement cross-runtime
ownership transfer.

The current pool and its buffers share the runtime lifetime. Buffers can outlive multiple epochs
within that runtime; transferring arena ownership across runtime boundaries remains planned.

## Long-term execution architecture (future work)

- One specialized megakernel execution regime is active at a time.
- The host manages transitions between execution regimes; sequential epoch replacement within the
  persistent AddFloat regime is implemented.
- Workload and memory ownership are explicit.
- C++ implements runtime orchestration; CUDA C++ implements device execution.
- Each persistent epoch has a cooperative termination path and confirmed retirement.
- Correctness and resource safety come before performance optimization.

PASS 01 implements the runtime-owned stream lifecycle. PASS 02 adds generation-checked handles and
runtime-owned buffers. PASS 03 backs those buffers with one CUDA memory pool, logical budget
accounting, pool statistics, and stream-ordered retirement. The persistent dispatcher supports
built-in operations and, since Kernel API PASS 05, registered Independent CUDA C++ bodies. Sequential
epoch identity and retirement remain under the Runtime's single authority.

### Implemented in PASS 04: bounded workload admission

The legacy public workload descriptor supports elementwise `AddFloat`; the mapping descriptor
supports `Saxpy` and `ClampedAffine` under Independent scope.
It names two input handles, one output handle, an element count, and access modes. Admission accepts
only `Read`, `Read`, `Write`, rejects output/input aliasing, checks the element byte-count for
overflow, validates all handle runtime identities and generations, and verifies every buffer is
large enough. Built-in mapped operation IDs remain a fixed compile-time dispatch set. Separately,
`cudmgkrnl/kernel.hpp` provides typed, compile-time developer-authored Independent bodies; these do
not require a built-in operation ID or central switch case. See the
[Kernel API architecture](kernel-api/architecture.md) for its eight-binding and 128-byte payload
contract.

`RuntimeConfig::submission_capacity` defaults to 16 and must be in the fixed range 1 through 1024.
The runtime preallocates that many completion records and queue entries at startup. `submit()`
validates and admits a descriptor, pins its buffers, and launches its CUDA kernel on the existing
stream before returning. At capacity, it throws `std::length_error` and admits no work. The queue
holds admitted work whose completion has not yet been observed; it is FIFO because every launch
uses the same stream. There is no background worker. `wait(handle)` synchronizes the stream and
settles all currently outstanding records. Status values include Submitted, Admitted, Executing,
Completed, Failed, and Cancelled. Submitted and Admitted are short internal transitions; status
normally reports Executing after `submit()` and Completed or Failed after synchronization. The GPU
may already have finished while a record still reports Executing, until the host observes completion.

Submission handles have their own type and carry runtime identity, record slot, and generation.
Completed, failed, or cancelled records remain queryable until that bounded record slot is reused;
reuse advances its generation, after which the old submission handle is rejected. A failed launch or
stream completion is reported by `wait()` and retained as Failed status. If stream completion fails,
resource references remain pinned until a later successful drain or shutdown retry.

Admission pins every referenced buffer generation. `release()` rejects a buffer with outstanding
submission references, so executing work cannot lose its device allocation. A successful wait
releases those references only after stream completion. Shutdown first revokes admission and drains
all launched work, then releases buffer allocations and destroys the pool. Submission launches
within `submit()`, so no accepted host-queued but unlaunched work remains at shutdown; an immediate
launch failure is recorded as Failed. A failed drain leaves dependencies intact for a retry. Calls
serialize with each other; there is no worker thread or second stream.

The ordinary path remains the reference path: admitted AddFloat launches its specialized kernel;
mapped operations and registered Independent bodies use their ordinary CUDA adapters on the runtime
stream. The explicitly activated persistent path is described below.

### Implemented in PASS 05 and extended through MAPPER PASS 03: persistent dispatcher

`activate_persistent_dispatcher()` is opt-in and requires all ordinary submissions to be settled.
It launches one persistent cooperative kernel on the same runtime-owned stream. The default is one
CTA of 128 threads. `RuntimeConfig::persistent_worker_ctas` can select a bounded multi-CTA grid;
the CUDA launcher checks cooperative-launch support and the compiled kernel's occupancy limit
before launch. A grid leader consumes tickets in FIFO order; all CTAs cooperatively perform bounded
AddFloat, SAXPY, clamped affine, SumFloat, or registered Independent work. Completion is published
only after the full grid finishes the command. SumFloat retains its separate collective branch.
Commands submitted after activation are handled by the same launch. `kernel_launch_count` is
cumulative for the Runtime lifetime and lets callers verify activation count. Published/completed
counters are cumulative diagnostic counts; command sequence numbers restart at zero for each
activation and refuse to wrap. Outstanding count reflects persistent submissions whose completion
the host has not yet observed.

The transport is one fixed-size `cudaHostAllocMapped` pinned ring, capped by the already bounded
`submission_capacity` (maximum 1024). The host is the sole producer and one cooperative worker grid
is the sole consumer;
Runtime calls serialize through its mutex. A ring slot contains a 160-byte tagged command. Built-in
commands retain their existing fields; registered Independent commands carry a device-callable
entrypoint and bounded 128-byte payload. Public handles are validated and buffers pinned by the host before a command is
published. Device code never resolves public identities. Submission records and ring slots are
separate: submission records are reusable only after terminal completion and generation advance;
ring slots are reusable only after the device completion sequence proves the prior command finished.

Publication uses aligned 32-bit `cuda::atomic_ref` system-scope release stores and acquire loads for
the mapped ring's producer sequence, completion sequence, stop flag, and startup state. The host
writes the full command before release-publishing its sequence; the device acquire-load observes
that payload before reading it. Cooperative grid barriers make the dispatch decision visible to
every CTA and ensure all workers finish before the grid leader stores completion; the host
acquire-load observes completion before releasing buffer pins or
reusing the ring slot. The ring uses monotonic 32-bit tickets within an activation and rejects
sequence exhaustion instead of wrapping. No cross-agent read-modify-write atomics are used. The
device must report mapped-host-memory support; otherwise activation is rejected. This relies on
CUDA's mapped-memory system-scope atomic load/store guarantees, including naturally aligned 32-bit
load/store operations when native host atomics are unavailable. See the
[CUDA C++ memory model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html)
and [mapped pinned memory guidance](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html).

Completion is not inferred from command consumption or a CUDA event. `status()`, `wait()`, and
`dispatcher_stats()` acquire-read the device completion sequence. `wait()` observes actual completion
while the kernel remains active and uses a bounded host timeout; timeout leaves the record and its
buffer pins intact. CUDA stream errors set the dispatcher Failed and remain observable. A failed
dispatcher is never force-terminated and its mapped ring and referenced allocations are not
reclaimed unless stream completion confirms kernel exit.

`drain_persistent_dispatcher()` stops new persistent submissions, release-publishes the stop flag,
lets all accepted commands finish, observes kernel exit, synchronizes the stream to confirm exit,
settles records, then frees the mapped ring. Shutdown performs this drain before pool frees and pool
destruction. A drain timeout or CUDA failure preserves resources for retry. The nonthrowing
destructor reports cleanup errors; if it cannot confirm dispatcher exit, it intentionally retains
the Runtime implementation and GPU-visible resources rather than reclaiming memory the kernel may
still access.

Because the persistent kernel occupies the owned stream, allocation, release, upload, download,
ordinary synchronization, and internal probe launches are rejected while it is Starting, Active,
Draining, or Failed. Prepare buffers and transfers before activation; drain before ordinary memory
operations. This avoids queueing a memory-pool operation behind a kernel that waits for host commands.
Ordinary per-workload CUDA launches remain available when the persistent dispatcher is inactive.

The persistent regime is a bounded command processor, not an unbounded kernel or a general GPU
scheduler. It supports fixed built-in operations and registered stateless Independent bodies under
the public Kernel API contract. The cooperative CTA count is selected explicitly and defaults to
one; oversized configurations are rejected rather than silently reduced. Dispatcher grid barriers
do not enable user grid synchronization, block-cooperative mapped operations, shared-memory
virtualization, or arbitrary CUDA bodies outside that contract. Custom suballocation, multiple
pools, and larger-scale scheduling remain future work.

### PASS 06 lifecycle clarification

Dispatcher states follow these admission and retirement rules: `Inactive` permits ordinary work;
`Starting` rejects submissions; `Active` is the only state that admits persistent commands;
`Draining` closes admission before publishing stop; `Stopped` means the stream has confirmed that
the kernel exited and the mapped ring has been freed; `Failed` rejects submissions and memory
operations while the ring or command references remain unresolved. Allocation/mapping failures
before a launch attempt free the ring (or retain it in `Failed` if `cudaFreeHost` itself fails).
After a launch attempt, startup failure publishes stop but retains the mapping. A stale mapped
`kernel_state` value is not sufficient to reclaim it.

A cooperative drain timeout transitions to `Failed`, keeps the ring and all outstanding buffer
pins, and is reported as a timeout. It never means the kernel stopped. A later explicit drain or
shutdown retry first synchronizes the owning stream; successful synchronization is the proof that
the launch has retired. Only then can the ring be inspected and freed. A synchronization failure
keeps the dispatcher failed and resources retained. CUDA stream query/synchronization failures
are reported as host-observed CUDA errors with exit unconfirmed, not as proof of a device kernel
fault. A successful stream sync with no device completion sequence for published commands still
fails settlement and retains references.

The runtime mutex remains held during persistent `wait()` polling. It protects the bounded
submission record, its generation, ring mapping, and shutdown/drain lifetime as one critical
section. Releasing it safely would require explicit waiter references on both the record and ring
plus coordinated shutdown; the current implementation does not add that lifetime machinery.
Consequently concurrent submit, drain, and shutdown serialize behind a persistent wait, bounded by
the wait timeout. This is a known host-side concurrency limitation, not evidence that device
execution is controlled by host barriers.

The host/device protocol remains the PASS 05 system-scope atomic protocol: payload writes precede
release publication; device acquire observes payload; CTA-wide barriers precede release completion;
host acquire completion precedes unpinning and ring-slot reuse. Drain closes host admission under
the same mutex before release-publishing stop. The kernel re-reads publication after observing
stop and exits only after consuming all published tickets. Ticket overflow is rejected. These
ordering guarantees rely on CUDA mapped-memory system-scope atomic semantics, not `volatile` or
stream ordering alone.

No CUDA fault-injection hooks are enabled in production or added in this pass. Hardware launch,
query, synchronization, mapping, and timeout failures therefore remain un-injected; their recovery
paths are source-audited only. Host synchronization can control publication/admission boundaries,
but it does not deterministically control when the GPU executes a command.

### PASS 06B verification

The checked-in test build adds a separate `cudmgkrnl_runtime_test` library with `CUDMGKRNL_TESTING`-only hooks for mapped ring allocation/mapping,
pre-execution launch rejection, startup confirmation faults, wait/drain query faults, timeout state
transitions, recovery synchronization failure, and mutex-held host checkpoints. The hook source is
not part of the production `cudmgkrnl_runtime` target or a `BUILD_TESTING=OFF` build. Injected recovery synchronization failure returns before
calling CUDA and therefore cannot authorize cleanup. Injected launch rejection skips the launch call
entirely. Injected startup/drain timeout and query faults after launch use a real persistent kernel;
the tests request stop and only retry cleanup through real `cudaStreamSynchronize`.

Host lifecycle tests execute on the RTX 3070 because the public Runtime requires a real CUDA stream
and pool. Their *fault decisions* are host simulations; they do not reproduce physical CUDA driver,
launch, or query failures. Prelaunch allocation/mapping failures and rejected launch are injected
before CUDA can create device work. The test matrix verifies that these failures do not report
Active, memory/re-activation admission is rejected while Failed, and recovery requires successful
real stream synchronization. Startup timeout/query and drain timeout/query retain the live mapping
until a real stream sync confirms exit. Test builds add mapped system-scope handshakes for command
execution and cooperative exit. For pinning checks, the device consumes the command descriptor,
publishes that phase, then pauses before dereferencing its input/output pointers while it acquire-
loads host hold/release words. For exit checks, the device similarly acknowledges its cooperative
exit point and waits. Tests observe these acknowledgments before checking buffer and ring retention,
release the device through host system-scope stores, and only then retry real stream synchronization.
A simulated recovery-sync error retains the ring and pins;
a subsequent real retry recovers. Persistent wait-query injection exposed a deadlock path: Failed
recovery synchronized before publishing stop, leaving the persistent kernel waiting forever. Failed
recovery and shutdown now release-publish stop before real stream synchronization.

Controlled concurrency checkpoints are reached while the named operation owns the Runtime mutex.
In the test-only mutex acquisition path, a failed `try_lock` records that the contender reached the
locked boundary before the owner gate is released. Tests wait for that signal, release the gate,
join every thread, and check terminal state/accounting. They cover wait versus submit, drain, and shutdown; submission
winning before drain; drain winning before a later ordinary submission; and competing drains.
These gates control host lock ordering only. They do not schedule a device instruction. Persistent waits now release the mutex between observations and during backoff; the
`WaitUnlocked` gate verifies admission/status progress and drain/shutdown while a waiter is paused.
Locked checkpoints still verify serialization within an observation. Submit after a completed drain is accepted on the ordinary
single-workload path; it is not published into the retired ring.

Ordering edges remain: the Runtime mutex serializes payload construction with admission closure and
ring retirement; system-scope release publication is observed by the device acquire load before
payload reads; CTA barriers make all output writes precede the device release completion store; the
host acquire load that reads that completion precedes the single reference-release transition; and
stream synchronization confirms launch exit before mapped-ring reclamation. Ring slots are selected
by ticket modulo capacity and cannot be republished until capacity admission and completion
observation have freed the slot; tickets reject `UINT32_MAX` exhaustion. CUDA stream order is used
for kernel launch/exit and pool work, not as a substitute for the mapped-memory system-scope atomics.

The Debug and Release suites physically exercised dispatcher startup, multiple FIFO commands,
completion while active, queue rejection, buffer pinning, ring reuse, repeated status/wait,
outstanding-work drain, repeated activation/drain, active shutdown/destruction, and numerical
results. The separate bounded epoch stress mode checks launch, publication, completion, and
numerical counts across sequential cycles. The lifecycle suite passed 10 consecutive
Release runs. Test-injected query/synchronization errors remain host-side simulations; actual CUDA driver
error paths, actual kernel execution faults, and actual OS allocation failures were not induced.
ThreadSanitizer was not run: the deterministic tests use CUDA Runtime objects and mapped GPU memory,
which TSAN cannot validate as device-side synchronization. The test suite does not claim TSAN
coverage of CUDA execution.

### PASS 07: sequential EBU execution epochs

An execution epoch is one bounded activation of the existing persistent command dispatcher. It is
an execution authority, not an allocation owner: the runtime's single CUDA pool and its buffers
survive epoch retirement. The runtime admits at most one current epoch. A successor can begin only
after the prior epoch is `Retired` and its ring is gone.

`begin_epoch()` reserves a runtime-local, monotonically increasing 64-bit generation before
activation and returns an `EpochHandle` only after startup is confirmed. `current_epoch()` exposes
the latest identity, including a failed startup, so callers can inspect and recover it after
`begin_epoch()` throws. A handle carries the runtime owner identity and generation; foreign handles
are rejected. Generation zero is invalid. The final generation may be used once, after which
creation fails with overflow rather than wrapping. Retirement diagnostics retain a bounded history
of 64 epochs; expired old handles fail lookup and can never authorize work.

`EpochState` is the sole lifecycle authority. The legacy dispatcher state is derived from the latest
epoch: `Starting`→`Starting`, `Active`→`Active`, `Draining`→`Draining`, `Retired`→`Stopped`, and
`Failed`→`Failed`; before the first epoch it is `Inactive`. State transitions and handle checks are
serialized by the existing runtime mutex. Startup failure keeps its reserved identity. Failure
before launch can be explicitly retired without GPU synchronization because no launch was attempted;
after a launch attempt, stop is published and the mapped ring remains until real stream
synchronization confirms exit. A timeout remains Failed and cannot permit a successor.

`submit(epoch, workload)` admits only if the handle belongs to this Runtime and identifies the
current Active epoch. Existing `submit(workload)` remains compatible: it uses the active epoch's
persistent ring while one is Active, rejects Starting/Draining/Failed, and uses the ordinary
single-workload kernel path when no epoch is active. Each persistent submission record stores its
epoch generation; its submission handle also captures that generation. Completion updates that
epoch's local counters and the existing Runtime-cumulative dispatcher counters. Epoch retirement
preserves completed submission handles under the existing bounded record reuse rules.

`drain_epoch(handle)` is idempotent after retirement. It closes admission under the mutex, publishes
stop, observes all published completions, confirms kernel exit using stream synchronization, settles
submission records and buffer pins, frees the ring, and only then records Retired. If failure occurs,
the epoch remains Failed with its diagnostic text and unresolved references. Recovery republishes
stop before synchronizing, as required by PASS 06B. A failed recovery cannot retire the epoch or
start its successor. Shutdown follows the same recovery path before reclaiming pool allocations.

`activate_persistent_dispatcher()` and `drain_persistent_dispatcher()` are compatibility wrappers
for `begin_epoch()` and the current epoch's drain. They do not create a second lifecycle authority.
The epoch handle remains inspectable after retirement while it is in the bounded history. Epoch
counters are local; dispatcher publication/completion and launch counters remain Runtime-cumulative.

On the RTX 3070 with CUDA 13.4, PASS 07 GPU tests execute sequential epochs A and B with the same
live buffer handles and verify FIFO numerics. They reject stale and foreign epoch authority without
publication and exercise competing begin, begin-versus-drain, competing drains, failed
startup/recovery, shutdown, and identity exhaustion. Fresh Debug and Release CTest each pass 3/3;
the GPU lifecycle suite passed 10 consecutive Release runs, and bounded sequential-epoch stress
passed 70 cycles, including eviction of the oldest status from the 64-entry history. The
`BUILD_TESTING=OFF` production build succeeds without test hooks. The GPU test library uses the PASS
06B-only fault and handshake hooks; production builds continue to exclude them.

### PASS 08: first-class C++ E2E verification and measurement

`cudmgkrnl_e2e` is a C++20 executable built only under `BUILD_TESTING` and linked to the production
`cudmgkrnl_runtime` library. It uses only public Runtime operations for scenarios and does not link
the test runtime or include the fault hooks. Existing host tests remain small API-shape checks;
`cudmgkrnl_runtime_gpu_tests` retains the low-level CUDA fault/handshake work; the E2E target covers
user-visible lifecycle, buffer, ordinary and persistent submission, epoch replacement, invalid
operations, accounting, seeded state changes, and measurements. The fast `smoke` suite is registered
in CTest. CUDA smoke, lifecycle, and E2E smoke targets share a CTest GPU resource lock and run serially.

The scenario table is explicit in `tests/e2e/scenarios.cpp`; adding a scenario does not require a
new testing dependency or runtime abstraction. `--list` is CUDA-independent. Smoke, correctness,
integration, stress, soak, performance, targeted-scenario, JSON, and CSV commands and resource
bounds are documented in [testing.md](testing.md). A seeded xorshift64* operation generator checks
the public contract against a small independent model and reports seed, operation index, expected
outcome, exception, epoch generation, model labels, and recent operation history. The CPU AddFloat
oracle reports the first mismatch; it never validates output using another GPU operation.

PASS 09 adds the collective `mapping::SumFloatDescriptor` to the same Runtime authority and bounded
resident ring. The ordinary path uses the Runtime stream; the cooperative path stores per-CTA double
partials in ring-owned bounded storage and commits one scalar before normal ticket completion. The
reduction contract and synchronization ordering are documented in
[pass09-reduction-design.md](mapping/pass09-reduction-design.md).

Unexpected scenario failures are fail-fast: after recording the failure, the runner does not start
another GPU scenario in that process. This is conservative because a public CUDA error can leave
device completion uncertain. Runtime cleanup remains governed by the PASS 06/07 retention rules;
an external process timeout is recommended for long manual stress/soak runs. The public API has no
ordinary queued-submission counter or public buffer/submission slot identity, so the harness does
not claim either observation. Pool reserved bytes are reported only as observations; logical live
bytes/count and public dispatcher/epoch counters are used for invariants.

Performance reports use steady-clock host boundaries, warmup, raw samples, median, nearest-rank
p95, minimum/maximum, and total timed duration. They distinguish submit-call latency from
submit-to-completion and count effective AddFloat bytes as logical traffic, not measured DRAM
traffic. No timing value is a correctness threshold. PASS 08's checked-in RTX 3070 baseline report
is a reproducible local observation for its documented CUDA/driver/build configuration; it is not a
cross-device performance guarantee. The current harness has no concurrent stress mode and no
runtime-level cancellation of an in-progress CUDA call.

The large CPU-oracle scenario exposed intermittent outputs where an operand was visible without the
other operand's addition. Runtime uploads/downloads had used synchronous `cudaMemcpy` after draining
the owned stream, while AddFloat ran on the runtime's nonblocking stream. The transfer was not
explicitly enqueued in that stream's order. PASS 08 now enqueues both transfer directions with
`cudaMemcpyAsync` on the owned stream and synchronizes that stream before returning. This makes
upload→kernel and kernel→download ordering explicit while keeping the public methods synchronous.
If stream synchronization fails, an internal `transfer_unconfirmed` guard blocks allocation,
release, transfer, submission, epoch start, and arena-stat queries; `synchronize()` or `shutdown()`
can retry confirmation before clearing the guard and reclaiming memory. The 1,048,576-element
oracle passed ten consecutive runs with the stream-ordered path. This production correction was
driven by the new E2E regression, not by a timing-only observation.

### PASS 14: host Runtime concurrency and lock lifetime

The host Runtime has one lifecycle mutex protecting mutable records, submission queues, buffer
slots/pins, epochs, recovery, and shutdown. At PASS 14, `wait()` held it through acquire observation,
stream-query checks, and fixed/adaptive scheduling sleeps; CUDA stream and memory operations can
also block while holding it. This serializes `status()`, submissions, drains, buffer operations, and
other waiters. The lock is a correctness safeguard as well as a head-of-line blocking cost, and
`std::mutex` does not promise fairness. PASS 14's controlled interleavings and multi-caller
diagnostic matrix found no repeatable lifecycle error; they did confirm that competing operations
can wait for the active command's host wait interval. The default remains fixed and adaptive remains
the low-latency opt-in policy. No lock scope or completion authority changed.

The source-grounded lock map, invariants, linearization points, deterministic test outcomes,
contention measurements, and proof obligations for any future unlock/relock design are in the
[PASS 14 concurrency audit](kernel-api/pass14-concurrency-audit.md) and
[PASS 14 results](kernel-api/pass14-results.md). Any future lock-lifetime change must preserve
Runtime and command-handle lifetime, epoch and record generation qualification, single retirement
authority, buffer pins, and confirmed device exit before resource reclamation.

### Persistent wait lock scope

Persistent `wait()` retains a move-only submission observation that prevents record reuse.
It holds the Runtime mutex for completion acquisition, record access, stream queries and
exactly-once retirement, then releases it between observations and throughout backoff/sleep.
Adaptive immediate retries also release/reacquire the mutex. No ring or stream access occurs
outside that lock; drain or shutdown may retire the ring while the waiter sleeps. Upon reacquisition,
terminal submission state is checked before further CUDA access. Record storage remains fixed and
its generation cannot be reused until observers release it. No fairness guarantee is added.
Ordinary stream waits and drain/recovery still hold the mutex during their blocking CUDA work.
Diagnostic lock timers exclude unlocked intervals and count each reacquisition.

See [wait unlock results](kernel-api/wait-unlock-results.md) for tests and measurement limits.
