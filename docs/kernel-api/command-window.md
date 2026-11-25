# Bounded device command window

`src/cuda/command_window.cuh` is a private, device-only scheduling primitive. It is
connected to the opt-in concurrent dispatcher described below. It reuses `DeviceCommand` and existing
32-bit command ticket identities within an immutable nonzero epoch. Eight fixed
slots carry descriptors and packed 64-bit ticket/state control words.

One scheduler calls `publish` and `retire`. Workers call `claim` and the successful
claimant alone calls `finish`. The scheduler publishes consecutive tickets without
wrap. A full window rejects admission. Each slot transitions Free → Ready → Running
→ Finished → Free. Publication release-orders the complete descriptor; an atomic
claim acquires it and grants exactly one worker execution ownership. Completion
release-orders worker writes; retirement acquires completion and advances only the
contiguous finished prefix. Out-of-order finished slots remain occupied until the
earlier work finishes. This conservative policy deliberately trades some window
utilization for simple bounded lifetime and ordered reuse.

A handle is epoch + ticket. Claim and finish compare the full ticket/state word,
so an old ticket cannot claim or finish a reused slot. The epoch is immutable while
users exist: destroying or resetting storage requires all users to have exited.
Tickets stop at UINT32_MAX; no wrapped command identity is admitted.

For CTA execution, one lane claims, broadcasts the descriptor, and finishes only
after every lane has completed all descriptor and output accesses. The tests use
CTA barriers for this. There is no whole-grid barrier in the primitive and no
assumption that every CTA runs the same command. Claimants must not access a slot
after finishing. `finish` is an ownership operation, not a public permission for
arbitrary threads to finish another worker's command.

## Scope and integration obligations

- Caller must establish cross-command independence before publication. Accepted
  operation tags are AddFloat, Saxpy, ClampedAffine and RegisteredIndependent;
  these tags alone do not prove compatible buffer accesses. SumFloat and unknown
  tags are rejected. No automatic dependency scheduler is implemented.
- This primitive uses device-scope atomics in device memory. CPU readers cannot
  consume its counters directly as a system-scope completion protocol.
- Existing Runtime buffer pins, generation checks and retirement remain authoritative.
  Future integration must publish verified completed-prefix progress through the
  existing ring's system-scope release/acquire protocol before releasing pins.
- Ring-entry reclamation and active-slot reclamation must have one defined protocol.
  Copying a command into the window never proves its buffers can be released.
- Stop, drain, failure/recovery and cooperative reductions still use the production
  dispatcher. The window introduces no thread, stream, public API or runtime mode.
- No performance improvement, lock-free progress or fairness claim is made.

## Tests

`tests/cuda/command_window_tests.cu` checks full capacity, consecutive ticket
admission, wrong epoch/zero ticket, reduction rejection, duplicate/early finish,
out-of-order completion with blocked prefix, slot reuse/stale identity and ticket
exhaustion. Eight CTAs (1,024 threads) compete for one command and must produce exactly
one successful claimant. A separate test assigns eight disjoint AddFloat commands
to eight CTAs, verifies every output, and retires the completed prefix. This tests
multi-CTA correctness; it does not measure simultaneous residency or a speedup.

Run `ctest --test-dir build/pass15-release -R command_window --output-on-failure`.
CTest also registers Memcheck, Racecheck and Synccheck when Compute Sanitizer is
available. Missing CUDA hardware is a skip (77), not evidence of physical execution.

Initial qualification on RTX 3070/CUDA 13.4: Release full CTest 37/37 passed;
Debug focused command-window tests 4/4 passed, including Memcheck, Racecheck and
Synccheck. Release full suite includes the same new sanitizer targets. Formatting
and diff whitespace checks passed. The full Debug suite was not rerun for this addition.

## Experimental batch executor

`src/cuda/command_batch.cuh` now connects the window to execution. One scheduler
CTA validates operation tags, fills available slots from an immutable batch, and
retires contiguous completion. Worker CTA leaders atomically claim ready slots;
all lanes execute the command using the existing `execute_device_command` adapter.
CTA barriers precede completion publication. Workers scan with rotated starting
slots and do not read the scheduler's non-atomic issued/completed counters. One
final cooperative grid barrier joins all workers before return.

The caller must use a cooperative launch with one scheduler CTA and at least one
worker CTA, a fresh nonzero-epoch window, and a zero-initialized device-local done
word. Done becomes 1 on success or 2 when metadata/operation validation fails.
The immutable command batch and every referenced allocation must survive confirmed
kernel exit. This is a finite device batch, not the production host-published ring
or a Runtime mode. Dependency validation is still a caller precondition: concurrent
writes to overlapping buffers are forbidden. Supported tags do not prove that
condition, particularly for registered bodies. No public unsafe dispatch API was added.

The GPU test now executes 1,024 mutually independent commands through eight slots
with 1, 2 and 8 worker CTAs, checks all outputs and the final completion prefix,
and checks unsupported-operation rejection without hanging workers. This proves
bounded refill/reuse and executor correctness under those tests, not a throughput
improvement or simultaneous residency measurement. The production sequential path,
reductions, pinned ring lifetime, stop/drain and recovery remain unchanged.

## Cross-command access policy

`src/execution/command_access.*` adds a host-only, pure bounded checker for up to
8 prospective active commands, each with up to 8 whole-allocation bindings. It
uses Runtime owner + allocation slot + generation and existing `AccessMode` values.
Shared reads are compatible. A shared allocation with any writer conflicts,
including within a command. Empty/oversized sets, invalid modes/identities, mixed
owners and inconsistent generations of one allocation slot fail closed as Invalid.
The result distinguishes malformed metadata from a valid but conflicting set.

This helper does not inspect live allocations or resolve public handles. Runtime
must construct its metadata after validating live handles under the existing
mutex, atomically retain buffer pins with admission, and keep those pins through
verified completion. Generation consistency alone cannot detect an independently
stale handle. Subranges are not inferred; undeclared device globals remain outside
this contract. The policy has no CUDA calls, synchronization or resource ownership.

Runtime now uses this helper under its opt-in admission guard; the experimental
device batch executor remains separate. It checks a prospective active set, not arbitrary chunks of a larger batch: checking
each chunk independently does not prove safety against commands still executing
from a previous chunk. Integration must check every newly admitted command against
all currently active commands, or validate the entire finite batch independently.
Conflicting work must remain ordered; sequential Runtime admission is unchanged.

Host tests cover all 9 pairs of Read/Write/ReadWrite modes, disjoint writes,
read-only aliases, write aliases, owner/generation mismatch, zero generation,
invalid access mode, empty/oversized inputs and all 64 bindings at capacity.
Focused Debug and Release tests passed. A standalone AddressSanitizer and
UndefinedBehaviorSanitizer run also passed. These host-only tests do not claim new
GPU execution evidence; the full GPU suites were not rerun for this pure helper.

## Runtime admission guard

`RuntimeConfig::persistent_require_independent_commands` defaults to false. When
true, persistent admission requires independent access against every command still
holding buffer references and bounds outstanding commands to eight. This setting
is an admission guard, not a concurrent GPU execution mode. The admission guard alone keeps sequential execution; the separate concurrent
execution setting below selects the new dispatcher. Ordinary submissions retain their
existing semantics, as do all default configurations.

All submission paths record whole-allocation access metadata only after live owner,
slot, generation, extent and alias validation. Under the same Runtime mutex, the
guard first observes verified persistent completion, checks the candidate itself,
checks it against every pinned command, checks active capacity, and then acquires
the candidate's pins and publishes it. Failed-but-unsettled records remain conflict
sources. Rejection occurs before candidate pin acquisition or ring publication.
No device timing or host timeout permits early pin release. Completed records can
retain metadata but are ignored once references are released.

AddFloat records two reads and an output write. Mapped SAXPY records ReadWrite for
its output; in-place SAXPY is normalized to one ReadWrite binding. ClampedAffine
records input Read/output Write. Registered bodies retain their declared logical
accesses, including repeated reads; alias validation remains authoritative. The
opt-in guard rejects SumFloat, which requires the collective execution path.

A controlled GPU test holds the first command while checking shared-read admission,
write/write and both read/write conflict directions, stale-handle rejection, the
eight-command bound, conflict with the last active command, mapped conflicts,
reduction rejection, unchanged accounting on rejection, verified outputs, and pin
release. A separate registered-kernel GPU test holds work while checking rejected
shared output and accepted distinct outputs, accounting, results and cleanup. Both
use the existing test hold hooks; no test hook is in the production library.

Ring integration is now available through the separate opt-in concurrent execution
mode below. Both settings remain disabled by default. Cross-command declarations still rely on developer bodies honoring their
buffer access contract; undeclared raw-pointer/global accesses are unsupported.

Runtime guard qualification on RTX 3070/CUDA 13.4: final full Release 42/42 and
Debug 42/42 passed, including registered-admission Memcheck/Racecheck/Synccheck.
Formatting and diff whitespace checks passed. During development, the first new
builtin test omitted its AddFloat operation tag; that fixture was corrected. The
new CUDA test also initially lacked its test-only compile definition; it was added
before the final full builds and suites. No throughput benchmark was run because
the production GPU scheduling path is unchanged.

## Opt-in concurrent Runtime execution

```cpp
RuntimeConfig config;
config.persistent_require_independent_commands = true;
config.persistent_concurrent_commands = true;
config.persistent_worker_ctas = 2;
```

Concurrent execution requires the admission guard; `start()` rejects a configuration
that enables concurrency without it. `persistent_worker_ctas` counts execution CTAs;
concurrent launch adds one scheduler CTA. Cooperative occupancy validation includes
that extra CTA and uses the actual concurrent kernel's resource requirements.
Default and guard-only configurations retain the existing sequential dispatcher.

`src/cuda/concurrent_dispatcher.cuh` implements the new path. Its scheduler acquires
CPU-published ring descriptors, copies them into the bounded device window, and
release-publishes the verified contiguous completion prefix through the existing
system-scope host watermark. Worker CTA leaders claim commands and their lanes use
the existing execution adapter. Startup and exit use cooperative grid barriers;
commands use CTA barriers, allowing different CTAs to execute different commands.
Finished slots remain occupied until the prefix catches up, so host command-ring
reuse and buffer retirement remain governed by the existing completion protocol.

The window/done storage is allocated from the Runtime's existing CUDA pool on its
stream before launch. It is bounded internal scratch, separate from the logical
user-buffer budget. It is retained with the ring after launch uncertainty, wait
failures or failed recovery. Reclamation occurs only after confirmed stream exit;
startup rejection before any launch uses the existing startup cleanup protocol.
No host code reads device-local window atomics directly. Ring and window identities
remain tied to the current epoch; every launch initializes a fresh device window.

Stop is acquire-observed and publication is rechecked after stop. The scheduler
continues through every published command before signalling workers to leave. All
CTAs join before kernel-state retirement; Runtime additionally confirms stream exit
before releasing scratch or the mapped ring. Failed-but-unsettled buffer pins are
still retained by the original Runtime authority. Reductions remain unsupported in
this opt-in mode, and conflicting commands are rejected rather than silently queued.

Physical tests hold command 1 on the GPU and observe command 2's execution marker
while both host statuses remain Executing (the prefix cannot skip command 1).
They then verify output, 1,100 further command/ring reuse iterations, shutdown with
pending work, injected wait timeout/query failure, drain timeout, failed recovery
synchronization followed by successful recovery, and startup timeout/query/launch
rejection. Test execution markers are not production completion authority. Registered
bodies and built-in AddFloat use the real Runtime path. Existing sequential tests
remain enabled. These are correctness tests, not a throughput or fairness claim.

Concurrent device-stage timestamp diagnostics and worker-hold observation hooks from
the sequential dispatcher are not implemented; the new tests use the command-1 hold
and executed-ticket hooks. No exact device performance attribution is claimed.

Concurrent ring integration qualification: final full Release 42/42 and Debug
42/42 passed on RTX 3070/CUDA 13.4, including the expanded concurrent lifecycle
suite under Memcheck, Racecheck and Synccheck. Formatting and diff whitespace
checks passed. Initial development failed to declare the new test observer as a
Runtime friend; that declaration was corrected before the final builds and suites.
No performance matrix or hardware-fault qualification was run for this integration.
