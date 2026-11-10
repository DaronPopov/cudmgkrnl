# PASS 15 — EBU Concurrent Engine Design

## Decision

PASS 15 establishes an independent, bounded host-side identity/claim primitive. It does not
integrate it with Runtime slots, submission records, CUDA, or the persistent command ring. The
existing `Runtime::Impl::mutex` remains the sole lifecycle authority until a later pass migrates
one complete ownership domain. The primitive is a qualification artifact and a migration seam,
not a runtime speedup.

## Problem and checked-out baseline

The checked-out source is authoritative at `0c8e9d09d2610a9c5d7107b96a1c87142668e7f0` on
`main`, tracking `origin/main`. There were 36 pre-existing unstaged deletions under
`docs/mapping/` and `docs/testing/`; they were preserved. The PASS 14 audit and results files are
present. The older `build/debug` cache points at a removed `/home/daron/persistocuda` source tree.
The regenerated Release tree ran 31/31 CTest tests before PASS 15 changes; the RTX 3070 was
available, with desktop graphics clients active. The run included configured GPU sanitizer tests.

PASS 14's diagnostic RTX 3070 matrix found head-of-line blocking: about 3.5 ms for one 1M-element
wait, about 7 ms for two waiters, about 14 ms for four; a status query took about 3.5 ms end-to-end
behind a wait despite about 0.1 us after lock acquisition. These are workload-specific host-call
measurements, not a universal case for lock-free code.

## Source-derived authority and lifetime map

| State | Storage and current authority | Dependencies and final transition |
|---|---|---|
| Runtime lifecycle/config | `Runtime::Impl` in `src/runtime/runtime.cpp`; one `Impl::mutex`; `admitted` atomic | Owns stream, pool, ring and registrations. Shutdown revokes admission, drains, then destroys dependencies. Concurrent object destruction and calls remain outside the API lifetime contract. |
| Device allocation | Fixed `std::vector<Impl::Slot>`; slot status/generation/size/in-flight/allocation under the Runtime mutex | `DeviceAllocation` belongs to the Runtime's CUDA pool and stream. Release marks retiring and enqueues free only after existing pin checks; slot reuse follows confirmed stream reclamation and generation advance. |
| Submission identity/description | Bounded `SubmissionRecords` vector; records contain generation, state, workload, held buffer handles, error, persistent ticket and epoch generation | Runtime chooses reusable terminal record only after references are released. A record is not independently concurrent or stable outside the mutex. Generation `UINT32_MAX` records are not reused. |
| Ordinary submission queue | Runtime vector of record indices, FIFO for one stream | Submit validates, pins, launches on the same stream, then records work. There is no background consumer and no accepted host-queued/unlaunched work at shutdown. |
| Epoch identity/history | `EpochHistory` vector, bounded to 64 entries, plus active epoch/ring fields in Runtime | History supplies generations and snapshots; Runtime alone transitions epochs. A new generation is allocated monotonically and overflow is rejected. |
| Persistent command storage | Mapped pinned `PersistentCommandRing` in CUDA declarations and Runtime | Host writes immutable command slot then system-scope release-publishes `published`; cooperative device consumer acquire-loads. Device `completed` release and host acquire establish GPU command completion. This ring is SPSC under the current Runtime mutex and is not an MPSC producer queue. |
| CUDA execution | One Runtime-owned stream, one device, one active sequential epoch | Stream ordering is the execution order. Stream synchronization or dispatcher completion evidence precedes pin release and resource cleanup. A failed query/sync retains unresolved ownership. |
| Test interleavings | `src/testing` gates/hooks; `tests/faults/interleaving_tests.cpp` | Hooks inspect or pause while Runtime mutex is held. They establish serialization outcomes, not concurrent-safe record lifetime. |

`Impl::mutex` is acquired by start/destruction, synchronize, allocate/release, upload/download,
all submission and registration paths, status/wait, begin/drain epoch, dispatcher and arena stats,
shutdown, recovery, and the private test hooks. `is_running()` reads the atomic admission bit;
immutable getters do not need the lock. Forwarding submit and drain overloads delegate to a locking
implementation. The mutex acquisition macro is instrumented only for diagnostic/test builds.

Blocking operations under this mutex include device discovery/selection; stream and pool creation;
pool allocation and free; stream synchronizations and memory copies; CUDA launches; pool queries;
dispatcher startup/drain/recovery polling (`cudaStreamQuery`); pinned-ring free; stream/pool
destruction; and policy `sleep_for` in `wait()`. Exact blocking behavior of CUDA calls depends on
driver/runtime state, but the host lock is held for their full duration. The PASS 14 lock table is
the operation-level audit; no attempt was made to turn every source line into a separate lock site.

### Existing linearization and evidence

* Admission and buffer pin increments happen under the mutex after identity, generation, access,
  capacity, and epoch checks. This is atomic relative to release/close because all callers share the
  same lock.
* Ordinary launch is enqueued to the single stream before submit returns; record and queue state
  remain protected by the mutex. Persistent publication is the system-scope release store to the
  ring's `published` watermark after command fields are written.
* Persistent observation is an acquire read of device `completed` followed by ticket, epoch, and
  record generation qualification. Ordinary observation uses CUDA stream query/synchronization.
* Completion state changes, one-time reference release, queue removal, and reusable record status
  are serialized under the mutex. A reported timeout or launch acknowledgment is not completion.
* Epoch close blocks admission while holding the mutex; drain publishes cooperative stop, observes
  dispatcher exit and stream completion, and only then frees mapped command storage. Failed drain
  retains the ring and dependent resources.
* Shutdown sets admission false, drains/synchronizes, releases pool allocations, destroys pool, then
  stream. It does not reset the device. A failed synchronization does not authorize cleanup.

## EBU laws applied to the next architecture

Identity is runtime + slot + generation; it is not a reclamation right. Each resource has one final
lifecycle authority. Admission and its lifetime claim linearize together. Published command data
is immutable. Device completion evidence precedes GPU claim release. A timeout, cancellation request,
or launch acknowledgment is not completion. Slot generation never wraps. Access compatibility
remains separate from lifetime and retains current Read/Write alias and ordering rules. Uncertain
completion preserves allocation, pins, stream, pool, ring and recovery state for retry/containment.

## Typed capability model

Keep public `BufferHandle`, `SubmissionHandle`, and `EpochHandle` as identity values. Internally,
use move-only `ResourceClaim` / `SubmissionObservation` values for temporary host lifetime, and one
`ExecutionAuthority` for ordered CUDA submission, completion evidence, retirement, epoch drain and
shutdown. An `AdmissionAuthority` validates the active epoch and atomically acquires the claims
needed for a command. Access intent remains an enum/value carried by validated immutable workload
metadata; it is not implied by a claim.

For async work, ownership must transfer from the producer's local command-build claims to the
immutable published command and then to an in-flight submission record. The producer's local RAII
destructor must not release the final device-use claim. Only the execution authority, after verified
completion or confirmed drain, releases in-flight claims. A failed CUDA observation leaves that
authority holding them. A record observer owns a separate short observation claim so record reuse
cannot race a waiter reading a snapshot.

Avoid public handle changes and a generic capability framework. The PASS 15 primitive has no
payload pointer and cannot by itself reclaim a CUDA allocation.

## Generation slot representation and protocol

`src/execution/generation_slots.*` uses a fixed, stable `Slot[]`, allocated once. Each slot has one
64-bit atomic control word:

| Bits | Meaning |
|---|---|
| 63..32 | 32-bit generation (zero is invalid) |
| 31 | live allocation bit |
| 30 | closing/revoked bit |
| 29..0 | outstanding host lifetime claims (max `2^30-1`) |

Vacant reusable state is `{next_generation, live=0, closing=0, refs=0}`. Live state sets bit 31.
Closing rejects new claims. A closed slot with outstanding claims remains live+closing. Last claim
release changes it atomically to the next vacant generation. If generation is `UINT32_MAX`, it
remains permanently live+closing with zero refs and is never reused. Constructor validation rejects
zero limits and out-of-range capacity. Smaller generation/claim bounds are constructor seams used
to force exhaustion in host tests; defaults are the full representation bounds.

All transitions are CAS on this single word, avoiding a generation-check/count-increment gap:

```text
vacant(g,0) --CAS allocate--> live(g,0)
live(g,n) --CAS acquire--> live(g,n+1)
live(g,n) --CAS close--> closing(g,n)
closing(g,1) --CAS final release--> vacant(g+1,0)   [unless g is max]
live(g,0) --CAS close--> vacant(g+1,0)               [unless g is max]
```

Allocation and close are `acq_rel` CAS operations; acquisition uses acquire CAS so it observes
published state, and release uses `acq_rel` CAS. Failed CAS reloads with acquire. Slot storage is
stable. A `Claim` is move-only and holds `shared_ptr<Core>`, so Runtime-like wrapper teardown can
revoke new admission while claim storage remains alive until the final claim is destroyed. The
table destructor closes every live slot. The API contract still forbids concurrent method entry
while the table object itself is being destroyed; shared Core protects outstanding claims, not a
dangling table reference.

The primitive's CAS operations are lock-free only if the platform implements 64-bit atomic CAS
without a library lock; this is not asserted or measured here. The API offers no wait-free or
fairness guarantee. `allocate()` scans bounded capacity and may throw when full. `acquire()` and
`close()` are bounded CAS retry loops under contention, but C++ does not guarantee a particular
thread's progress.

### State and reclamation boundary

The primitive's claim count proves only that its registered host claims have settled. It has no
GPU-completion source, no payload destructor, and no authority to free caller-owned data. A future
resource integration must retain one GPU claim until verified completion and must separately prove
that no observer can dereference payload while reclamation occurs. Generation lookup alone is not
that proof.

## Command streaming design decision

Do not add a host command queue in PASS 15. A bounded MPSC ring using per-slot sequence numbers can
reserve ticket `t` with CAS, write an immutable command, then release-publish the slot sequence;
the single consumer acquire-loads the expected sequence. The consumer cannot skip an earlier
reserved but unpublished ticket when a later ticket is ready. This preserves FIFO but lets a
stalled producer block consumer progress. A producer RAII reservation can publish a cancellation
tombstone on ordinary unwinding, but cannot recover from thread termination or process failure
between reservation and publication. Reservation consumes capacity and cannot simply roll back once
later ticket reservations exist. Use a 64-bit monotonic ticket and stop before wrap; do not compare
wrapped sequence values as if unbounded.

Capacity is bounded: producers must get backpressure/full before reservation. Epoch close must first
close admission and wait for admitted producers to either publish or cancel their reservation, then
consumer drains through the close watermark. Shutdown must account for producers between admission,
reservation, command publication, CUDA enqueue, completion, observation and retirement. A one-bit
gate is insufficient; a future admission gate needs a combined closing+producer-claim transition,
and each published command needs retained resource claims.

The queue's common operations may be lock-free, but the complete FIFO queue does not guarantee
consumer progress while a prior producer is suspended in a publication gap. Therefore describe it
as bounded MPSC with ordered publication and possible head-of-line blocking, not as a lock-free
queue. Per-slot wait/notify or condition variables also have scheduler-dependent wakeup and do not
remove the gap. Preserve the existing GPU-visible SPSC ring ABI and single consumer.

## Completion, observation and retirement

Keep a single `ExecutionAuthority` as the only CUDA observer and final retirement authority. It
publishes immutable completion snapshots (handle generation, terminal state, error, completion
sequence) into stable submission slots. Status reads acquire an observation claim and return a
snapshot without entering the CUDA polling loop. A waiter may wait on a per-record condition
variable or atomic generation/state notification, but it must reacquire/validate the same record
generation after waking. `atomic::wait` only blocks until the atomic differs and has no fairness or
deadline guarantee; timed waits need a condition variable or bounded polling policy. Notification
is not completion evidence; only the execution authority's CUDA query/sync or acquired device
completion watermark is evidence.

The execution authority CASes a record from executing to completion-evidenced exactly once, then
releases GPU claims and marks retirement complete. Record reuse waits for both retirement and all
observation claims to drain, then advances generation. Multiple waiters may observe; only one
authority retires. Shutdown closes admission, waits for in-progress admission claims/reservations,
drains published commands, synchronizes the one stream, retires settled records, closes slots, and
destroys CUDA dependencies only after confirmed success. Failed sync/drain preserves unresolved
records and resources for retry. Waiter-held observation claims prevent record destruction/reuse;
the Runtime object itself must still outlive those calls.

## Epoch and shutdown protocol

Future epoch gate is one packed control word or equivalent atomic state containing generation,
closing state and admitted producer count. `try_admit(epoch)` increments only if generation matches
and gate is open; close atomically flips open to closing while preserving admitted count. The final
producer decrement makes the close watermark stable. A producer must acquire all resource claims
before it becomes counted as admitted, or must be counted first and roll back every acquired claim
on rejection; there may be no late success after close's linearization point.

After producer admission reaches zero, execution authority consumes all commands published before
the watermark, drains the cooperative dispatcher and confirms stream completion/dispatcher exit.
Only then are command pins and mapped ring storage released and epoch marked retired. A producer
that already submitted CUDA work leaves claims on the submission until stream/device evidence.
An observer that saw completion does not retire; retirement remains the single authority's act.
Recovery failure retains gate closed and resources owned. No implicit reset, multiple stream, or
multiple active epoch is introduced.

## Alternatives and tradeoffs

| Choice | Benefit | Cost / decision |
|---|---|---|
| Global mutex baseline | One clear authority; existing invariants and rollback are understandable | Head-of-line blocking includes CUDA calls and sleeps. Keep until a complete ownership domain migrates. |
| Fine-grained mutexes | Lower implementation risk; per-subsystem authority can preserve ordinary C++ semantics | Lock ordering and cross-domain atomic admission/pinning are difficult; holding locks across CUDA still blocks their domain. Candidate first migration only after ownership graph is explicit. |
| Generation-indexed atomic slots | Stable bounded storage and atomic claim-vs-close linearization; stale identity rejection | Does not prove GPU completion or protect arbitrary payload unless every use participates. Implemented as host-only foundation, not integrated. |
| Bounded MPSC command queue | Separates producer admission from one ordered consumer; bounded memory/backpressure | Reservation holes, cancellation and epoch close are hard; queue can stall behind reserved unpublished head. Deferred. |
| Dedicated engine thread | One CUDA owner; producers can enqueue and wait on snapshots; no caller runs CUDA observation | Adds thread lifecycle, wakeups, queue failure modes and latency; could simplify CUDA ownership but not yet justified. Deferred pending comparison. |
| Direct producer admission / caller consumes | Avoids permanent worker and may reduce tiny-command latency | Producers competing to become consumer recreate election/serialization and complicate gaps and CUDA thread/device affinity. Existing authority remains direct in this pass. |

Lock-free labels are not a goal. A short fine-grained critical section can outperform atomics and
condition-variable wakeups for small workloads. Measure admission, whole-call latency, CPU and
confirmed throughput only after a safe runtime integration; never compare a slot microbenchmark to
GPU end-to-end time.

## Migration plan for PASS 16

1. Add internal admission gate and observation lifetime claims around one submission-record read
   path, without changing buffer or execution authority.
2. Keep all CUDA calls and final record retirement owned by the existing Runtime mutex. Prove that
   status snapshots can read a stable immutable published state independently.
3. Extend deterministic interleavings for status vs wait/reuse, close vs admitted producer, and
   shutdown vs claim release. Preserve existing fault hooks and negative tests.
4. Only then consider moving ordinary submission admission into a bounded producer path. Keep one
   stream and one execution authority; do not modify the device ring ABI.
5. Benchmark wait/status, wait/submit, wait/drain and 1/2/4 waiters against PASS 14 with host and
   device timing boundaries stated independently.
