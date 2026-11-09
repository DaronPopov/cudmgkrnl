# PASS 14 — Runtime Concurrency and Lock Lifetime Audit

## Scope and source

Audited `Runtime::Impl` and public entry points in `src/runtime/runtime.cpp`, the API in
`include/cudmgkrnl/runtime.hpp`, submission records, epoch history, fault/interleaving tests, and
the PASS 10–13 architecture/results. The audit started at `2733337ee508db667fed08d018a44858c4595941`
on `main`, equal to `origin/main`. No production synchronization, dispatcher, command ABI, or wait
policy was changed. The diagnostic lock counters are compiled only in the diagnostic runtime;
test builds have a test-only contention hook.

## Lock ownership map

There is one per-Runtime lifecycle mutex, `Impl::mutex`. Ordinary runtime APIs acquire it once; no
nested Runtime mutex order exists. Diagnostic/test hooks that inspect the Runtime use the same
mutex. The testing `Gate` has its own mutex/condition variable, but a test pauses at a checkpoint
while the Runtime lock is held, and the controlling test thread never acquires the Runtime lock
while holding the Gate lock. No inversion was found in the inspected paths. Calls on the same
Runtime are serialized; a `std::mutex` gives no fairness guarantee.

| Operation family | Runtime lock | Blocking / CUDA work while held | State and operations serialized |
|---|---|---|---|
| `start`, `begin_epoch`, compatibility activation | Yes | Device discovery, stream/pool creation, cooperative dispatcher startup/query loop | Admission, stream/pool, epoch/ring ownership; blocks all same-Runtime API calls |
| ordinary and resident `submit` overloads; registered-kernel registration | Yes | Validation, pin bookkeeping, launch/publication; CUDA selection/launch and some launch checks | Records, queue, ticket, epoch admission, pins, registrations |
| `wait`, `status`, dispatcher stats | Yes | `wait` loops through acquire observation, stream query and policy sleep; status/stats observe and may settle completions | Records, completion watermark interpretation, retirement/pin release; blocks submit, other waits, status, drain, release |
| `epoch_status`, current epoch, current handle/identity getters | Yes where implemented; immutable config getters are lock-free | No deliberate wait, but status snapshots walk records/queue | Epoch history and lifecycle state |
| `allocate`, `release`, `upload`, `download`, `synchronize`, arena stats | Yes | Pool allocation/free, stream synchronization, memory copies, pool queries | Buffer slots/generations, allocations, transfer confirmation, pins/accounting |
| `drain_epoch`, dispatcher drain, `recover` | Yes | Stop publication, observation/query loops, stream synchronization and recovery | Epoch admission/retirement, ring, records, pins and recovery state |
| `shutdown`, destructor cleanup | Yes | Recovery/drain and stream synchronization; pool frees and stream/pool destruction | All Runtime-owned resources and terminal state |
| `is_running`, `device_id` | No | None | `admitted` is atomic; device id is immutable after construction |

The full API includes overloads that forward to the locking implementation; forwarding layers do
not acquire a second lock. `wait()` sleeps while holding the mutex. `status()` does not sleep by
policy, but it can contend behind an existing wait and performs authoritative observation while
locked. Allocation, release, transfer, startup, drain, and shutdown may wait on CUDA while locked.
These are intentional serialization points today, not by themselves evidence of incorrectness.

Concurrent object destruction with any method is outside a safe object-lifetime contract: the
destructor cannot make a dangling `Runtime&` safe. The Runtime must outlive all callers. Concurrent
`shutdown()` with ordinary calls is serialized by the mutex, but a blocked caller may hold the
mutex ahead of shutdown. `is_running()` reads `Impl::admitted`, which is `std::atomic<bool>`; a
standalone ThreadSanitizer reproducer completed without a report. It does not make concurrent
destruction safe.

## Lifecycle invariants and linearization

The mutex is the single host authority for mutable submission records, queue, slots/pins, and epoch
history. System-scope CUDA release/acquire operations, not the host mutex, order host/device ring
publication and completion.

| Transition | Linearization/evidence | Required invariant |
|---|---|---|
| Admission | Under the mutex, after validation and before a persistent record is published | No device use before admission; only the current active epoch accepts work |
| Pin ownership | In-flight references are acquired before command publication; rollback handles failed setup | Buffer release cannot succeed while a command references the buffer |
| Publication | Device-visible `published` release store after the ring command is prepared | Ticket and slot identity agree; producer cannot expose a partial command |
| Observation | System-scope acquire load of `completed`, followed by ticket/epoch and record generation checks | A scheduling decision is never completion evidence |
| Completion/retirement | Under the Runtime mutex, after verified watermark and record qualification | At most once; pins release only after verified command completion |
| Epoch close/retire | Admission changes and drain/recovery protocol under the same mutex; `Retired` only after confirmed dispatcher exit | No successful late submission; unresolved work and pins survive failed recovery |
| Shutdown | `admitted=false` while locked, then drain/synchronize and resource cleanup | No CUDA-accessible resources are destroyed before synchronization confirms safety |

`timeout` records an error / failed epoch but does not prove device completion. Query and recovery
failures retain unresolved ring/resources. A new epoch cannot bypass an active or failed epoch's
required recovery. Ticket, epoch generation and record generation jointly qualify a handle, which
prevents ring wrap/reuse from authorizing stale retirement. Shutdown does not treat a host timeout
as device exit.

## Deterministic concurrency qualification

`tests/faults/interleaving_tests.cpp` uses bounded test gates/checkpoints and held resident work to
control lock ownership, rather than choosing interleavings through sleeps. The changed tests add
two waiters on distinct commands, timeout concurrent with a device-published completion, three
submissions filling the fixture's queue behind a waiter, and buffer-release attempts while a command is unresolved.
Existing neighboring cases cover two
waiters on one handle, wait/status, wait/shutdown, submit/drain, drain/submit, begin/drain, competing
drains, recovery/status, and epoch identity. The completion-race hook only watches already-existing
published/completed system-scope watermarks; it neither retires nor mutates command state.

| Interleaving | Established outcome |
|---|---|
| Two waiters, different commands | Serialized at the Runtime mutex; both return after their own qualified completion |
| Two waiters, same command | Serialized; second sees settled record and does not retire twice |
| `wait` vs `status` | Status waits behind the waiter; later result reflects the same acquire-verified record state |
| Submission vs `wait` | Serialized. A submission can proceed only after wait releases the mutex; admission and publication remain atomic with respect to host lifecycle mutations |
| Submission vs drain | Whichever owns the mutex first linearizes. After drain closes the epoch, stale/late admission fails; earlier accepted work drains |
| Submission vs epoch transition | Same serialization rule; no submission crosses into a successor using an old epoch handle |
| Timeout vs completion | Timeout does not retire; after the test confirms published completion, a later status acquire-observes and retires safely |
| Shutdown vs blocked waiter | Shutdown waits behind the waiter, then drains/synchronizes before destruction |
| Recovery/drain vs status | Status serializes behind recovery and observes resulting epoch state |
| Buffer release vs unresolved command | Rejected while `in_flight` references remain; release succeeds after verified completion and drain |

Debug and Release full CTest suites were run; see [PASS 14 results](pass14-results.md). These tests
establish the tested outcomes, not a general fairness guarantee. Test checkpoints deliberately
hold the lock to make serialization observable; that part is not a timing benchmark.

## Contention and progress

The diagnostic runtime records relaxed atomic acquisition count, failed-`try_lock` contention
count, aggregate and maximum acquisition wait, and aggregate and maximum hold duration. A small
Release matrix ran fixed and adaptive, with 12 command iterations per process and three independent
process repetitions per case. The workload was a verified 1,048,576-element AddFloat command; the
same geometry and bodies were used between policies. Scenarios were 1/2/4 waiters, wait+status,
wait+submission, and wait+drain. Device timestamps were disabled. Raw JSON and environment samples
are in `docs/kernel-api/diagnostics/results/pass14/matrix/`.

On this RTX 3070 run, single-wait medians for the 1M-element job were about 3.5 ms under both
policies. Two waiters took about 7.0 ms per pair, and four about 14.0 ms, consistent with serialized
`wait()` calls; it is not concurrent completion throughput. Under wait+status, status query p50 was
about 0.1 us once it acquired the mutex, while the competing status operation's total latency was
about 3.5 ms (mostly waiting behind the current wait). For wait+drain, the drain call similarly
waited about 3.7 ms. Under wait+submit, a submit that won the mutex first could complete its host
admission in a few microseconds, while one queued behind wait could wait milliseconds. Ordering
varied by scheduler and policy; there is no FIFO lock guarantee.

Adaptive and fixed latency medians overlap in these longer jobs; adaptive does not produce the
large relative improvement seen on tiny work. The diagnostic data shows sizeable lock occupancy
from the blocking operation itself. It does not separate mutex queue time from OS scheduling delay
with perfect precision: `steady_clock` brackets lock acquisition, while the diagnostic `try_lock`
path slightly changes acquisition cost. A diagnostic build also uses atomics and two clock reads per
lock. All records are bounded by the benchmark's per-process output; there is no hot-path I/O.

The four-waiter run has more contention and each waiter progresses in sequence. The measurements
show temporary serialization, not starvation: every bounded test waiter and competing operation
completed. `std::mutex` does not promise bounded wait or fairness, so sustained arrivals could
produce unfairness that these finite runs do not rule out. Fixed sleeps release CPU but keep the
mutex; adaptive consumes more waiter CPU and can increase lock occupancy while active.

## Unlock/relock feasibility

Do not unlock `wait()` around its observation or sleep without a separate lifecycle design. Once
unlocked, another caller could drain/retire the epoch, reuse a record slot, advance its generation,
release a pin, shut down the Runtime, or recover a failed dispatcher. A safe design would need to:

1. Keep the Runtime implementation alive across the unlocked interval and prevent destruction.
2. Retain a stable command/epoch identity and revalidate ticket, epoch generation, record
   generation, and status after reacquisition.
3. Ensure exactly one caller arbitrates completion and retirement; waiters must tolerate another
   caller having retired the record.
4. Preserve pins and ring storage until acquire-verified completion and confirmed dispatcher exit.
5. Define shutdown, recovery, timeout, cancellation, and waiter wake-up ordering, including CUDA
   calls that currently run under the mutex.
6. Ensure lock reacquisition cannot starve or deadlock with any new lifetime mechanism.

This likely requires a stable lifetime/pinning rule and an explicit retirement arbitration point;
neither should be invented solely to shorten lock holds. PASS 14 did not add atomics, references,
conditions, or another mutex. The observed cost is measurable but not sufficient evidence that an
unlock/relock change is safe or necessary.

## Decision

The mutex is both a correctness safeguard and a performance/concurrency limitation. It is most
visible to callers that need the lock while a waiter is sleeping or a CUDA sync/drain is in
progress. No reproducible lifecycle correctness failure was found in the tested interleavings or
Compute Sanitizer runs. The largest confirmed concern is head-of-line blocking, with no fairness
guarantee. Retain the current architecture for now; if production workloads require concurrent
progress, make the next pass a narrowly scoped design/benchmark for wait lock lifetime, with the
proof obligations above as gates. Do not change locking before that evidence and design exist.
