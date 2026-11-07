# PASS 03 — Internal runtime decomposition

## Qualification summary

**Status: QUALIFIED for the scoped internal decomposition.** The starting revision was
`6ab99b1e56284841dc0f3f4d7a9fd8ed30145e63` on branch `main`, with a clean worktree and
`main...origin/main`. The ending source tree is still based on that commit; PASS 03 changes are
present in the working tree and are not committed. At report completion, `HEAD` remains
`6ab99b1e56284841dc0f3f4d7a9fd8ed30145e63` and branch remains `main`; modified paths are
`CMakeLists.txt`, `docs/architecture.md`, `docs/refactoring/migration-plan.md`, and
`src/runtime/runtime.cpp`, with untracked additions `docs/refactoring/pass03-decomposition.md` and
`src/execution/{epoch_history,submission_records}.{hpp,cpp}`. No files were removed. The public
API, CUDA protocol, runtime lifecycle authority, and resource-safety behavior remain unchanged.

The checkout was built with GNU C++ 15.2.0, NVCC/CUDA Toolkit 13.4.92, CMake/Ninja, and an NVIDIA
GeForce RTX 3070 (SM 8.6, CUDA runtime and driver 13.4). Debug and Release CTest each passed 4/4
with no skips. Public E2E smoke passed 2/2, correctness 5/5, and integration 10/10 on that GPU. A
fresh `BUILD_TESTING=OFF` production build and a separate C++20 consumer compile/link passed.

## Starting `Runtime::Impl` inventory

`Runtime::Impl` began in `src/runtime/runtime.cpp` as the owner of all host-side runtime state.
Every ordinary public operation and internal test-hook access is serialized by its mutex. The
following table records the mutable state before extraction and its owner afterward.

| State family / fields | Existing readers and mutators | Invariant and failure behavior | PASS 03 owner |
|---|---|---|---|
| `config`, immutable `identity` | all Runtime methods; test probe | one runtime identity; identity exhaustion throws | `Runtime::Impl` |
| `stream`, `pool`, `admitted`, `stopped` | `start`, `synchronize`, transfers, submissions, dispatcher operations, `shutdown`, destructor | one stream/pool; admission revoked before teardown; failed drains retain resources | `Runtime::Impl` |
| `mutex` | public mutating methods, observer methods, test hooks | serializes public admission, transitions, device observation, and cleanup | `Runtime::Impl` |
| `transfer_unconfirmed` | upload/download, admission checks, synchronize/shutdown | enqueue without confirmed completion blocks use; only confirmed synchronization clears uncertainty | `Runtime::Impl` |
| `logical_bytes`, `allocation_count` | allocate/release/stats/shutdown | budget accounting tracks admitted live allocations; free enqueue retires logical accounting | `Runtime::Impl` |
| `slots` and nested slot `generation`, `status`, `size`, `in_flight`, `DeviceAllocation` | allocate/release/transfer/submit/reap/shutdown and probe | generation/owner/live checks; pins prevent release; free is completed before slot reuse | `Runtime::Impl`; no allocation extraction |
| `submissions` | submit/status/wait/observation/settlement/drain/shutdown | fixed capacity; generation-safe reuse only for terminal, unpinned records; async completion is observed by Runtime | `detail::SubmissionRecords` owns bounded record storage and local identity selection/validation; Runtime controls all transitions and pins |
| `queue` | submit, persistent observation, settlement, epoch checks, stats, shutdown | queue contains admitted outstanding records; drain and shutdown settle before clearing | `Runtime::Impl` |
| `epochs`, next generation, exhaustion | begin/current/status/drain/submit/completion accounting and test generation seam | monotonic nonzero identity, no wrap, history bounded to 64, expired handles fail | `detail::EpochHistory` owns generation allocation and bounded lookup/storage; Runtime controls lifecycle transitions |
| `host_ring`, `device_ring`, `ring_epoch_generation` | begin, submit, observe, recover/drain, shutdown, test hooks | mapped host/device views are retained until confirmed dispatcher exit | `Runtime::Impl` |
| `commands_published`, `commands_completed`, `kernel_launch_count` | submit, completion observation, stats | publication/completion order and cumulative diagnostics stay coordinated with ring/records | `Runtime::Impl` |

The persistent ring remains `detail::PersistentCommandRing` in
`src/cuda/persistent_dispatcher.hpp`. The ring and the device kernel define the shared host/device
protocol; neither was edited. `DeviceAllocation` remains the stream-ordered allocation mechanism
under `src/memory/`, while Runtime decides when allocation transitions are safe.

### Method disposition

| Existing method / operation | PASS 03 decision | Reason |
|---|---|---|
| `release_references` | Retained in Runtime | It couples a submission record to allocation slot generations and pin counts. |
| `settle_submissions` | Retained in Runtime | It translates confirmed stream completion into record states and pin release. |
| `fail_executing` | Retained in Runtime | CUDA synchronization failure marks queued work failed but cannot release its pinned resources. |
| `reap_retired` | Retained in Runtime | It requires stream-ordered free completion before clearing allocation identity and advancing generation. |
| submission reusable-slot search and generation advance | Extracted to `SubmissionRecords::acquire_reusable` | Pure bounded record selection with the existing terminal-and-unpinned condition. It does not observe GPU completion or release pins. |
| submission generation/epoch validation | Extracted to `SubmissionRecords::validate` | Centralizes identical validation in `status` and `wait`; runtime owner and slot-range checks remain in Runtime. |
| `current_epoch`, `find_epoch` | Representation moved to `EpochHistory::current/find`; forwarding wrappers removed | These were bounded record lookup operations. |
| epoch ID allocation and history eviction | Extracted to `EpochHistory::reserve_starting` | Allocates a Starting identity and applies the existing 64-record bound; Runtime decides whether and when to call it. |
| `set_epoch_state`, `fail_epoch`, `dispatcher_state` | Retained in Runtime | They change or derive lifecycle/dispatcher state and must remain under the single coordinator. |
| `observe_persistent` | Retained in Runtime | Completion observation releases allocation pins, updates submissions, epoch counters, and runtime counters in one critical section. |
| `require_memory_ops_available`, `require_transfers_confirmed` | Retained in Runtime | These enforce cross-domain authority and uncertain-transfer policy. |
| `recover_or_drain_dispatcher`, `drain_dispatcher` | Retained in Runtime | They own the stop publication, stream query/synchronization, exit proof, ring reclamation, submission settlement, and retirement order. |
| `submit_impl` | Retained in Runtime | It coordinates workload validation, epoch admission, buffer checks/pinning, bounded record reservation, kernel/ring publication, and returned identity. |
| Runtime startup, shutdown, destructor cleanup | Retained in Runtime | They own device/stream/pool and all resource ordering, including uncertain GPU completion. |

The test-only `set_next_epoch_generation` seam now delegates the identity counter update to
`EpochHistory`; it still takes the Runtime mutex and retains the prior state checks. No new
allocation-ready recovery state was added. In particular, a failure of the synchronization after
`cudaMallocFromPoolAsync` can leave the slot in `allocating`, logical bytes charged, and allocation
retained. That behavior remains an unresolved recovery question and was not moved or altered.

## Extraction decisions and module contracts

### `src/execution/submission_records.{hpp,cpp}`

`SubmissionRecords` owns only the fixed-size vector of record values, reusable slot selection, and
record-generation/epoch-generation validation. It is not a queue, executor, or completion tracker.
The active queue remains in `Runtime::Impl`; Runtime still decides whether work is admitted,
increments buffer reference counts, launches ordinary work or publishes a persistent command,
observes completion, changes terminal states, and releases references. Capacity still comes from
`RuntimeConfig::submission_capacity`, whose existing maximum is 1024. Generation `UINT32_MAX`
records are not reused.

The existing stale submission error and reusable predicate are retained. `status()` and `wait()`
still check handle validity, runtime ownership, and slot range before generation validation.

### `src/execution/epoch_history.{hpp,cpp}`

`EpochHistory` owns the monotonic next identity, exhaustion bit, and bounded vector of `EpochRecord`
values. `reserve_starting()` performs the same identity-consumption and oldest-record eviction order
as the previous `begin_epoch()` code and inserts a `Starting` record. It has no CUDA dependency and
does not activate, drain, fail, recover, or retire epochs. The coordinator mutates lifecycle state
under its existing mutex and sequences every GPU-visible transition.

History remains bounded at 64 entries; zero remains reserved; the final `uint64_t` generation is
usable once and the next reservation throws the same overflow error. The existing test seam uses a
private setter while holding Runtime's mutex.

No `runtime_impl.hpp`, allocation registry, epoch controller, virtual interface, callback, or extra
CMake library was introduced. The helper headers include only the public Runtime contract types
needed to define their private record values; they are reachable only through the private `src/`
include root.

## Dependency graphs

### Before

```mermaid
flowchart TD
  Public[Public Runtime API] --> Impl[Runtime::Impl in runtime.cpp]
  Impl --> Slots[Allocation slots and pin state]
  Impl --> Submissions[Submission records and queue]
  Impl --> Epochs[Epoch identities and history]
  Impl --> CUDA[Stream, pool, CUDA launch and synchronization]
  Impl --> Ring[Mapped command ring and persistent dispatcher]
  Slots --> Allocation[DeviceAllocation]
  CUDA --> Kernels[AddFloat and dispatcher kernels]
  TestHooks[Test-only hooks and probe] --> Impl
  E2E[Public E2E] --> Public
  E2E --> Production[Production runtime target]
```

### After

```mermaid
flowchart TD
  Public[Public Runtime API] --> Coordinator[Runtime::Impl coordinator]
  Coordinator --> Records[SubmissionRecords: bounded records and identity]
  Coordinator --> History[EpochHistory: bounded identity and history]
  Coordinator --> Slots[Allocation slots, pins, and reclamation policy]
  Slots --> Allocation[DeviceAllocation]
  Coordinator --> CUDA[Runtime stream, pool, kernel launch and synchronization]
  Coordinator --> Ring[Mapped command ring and persistent dispatcher]
  CUDA --> Kernels[AddFloat and dispatcher kernels]
  TestHooks[Test-only hooks and probe] --> Coordinator
  E2E[Public E2E] --> Public
  E2E --> Production[Production runtime target]
```

The production and test runtime targets compile both private execution bookkeeping sources. Only
the test target additionally compiles `src/testing/runtime_probe.cu` and
`src/testing/runtime_test_hooks.cpp` and defines `CUDMGKRNL_TESTING`. E2E remains linked only to
`cudmgkrnl_runtime`. The graph is acyclic; the two helpers have no CUDA runtime calls and no
dependency on Runtime internals.

## Before/after source size

Counts are `wc -l` / bytes on the starting and resulting checkout. The old combined implementation
was 1,122 lines / 53,971 bytes. The coordinator is now 1,064 lines / 51,437 bytes. The extracted
private modules are:

| File | Lines | Bytes | Responsibility |
|---|---:|---:|---|
| `src/execution/submission_records.hpp` | 47 | 1,631 | Private submission record and bounded storage API |
| `src/execution/submission_records.cpp` | 49 | 1,867 | Reuse selection and stale identity checks |
| `src/execution/epoch_history.hpp` | 41 | 1,253 | Private epoch record and bounded history API |
| `src/execution/epoch_history.cpp` | 46 | 1,527 | Generation reservation, current lookup, history lookup |

The runtime translation unit shrank by 58 lines. Total lines across coordinator and new modules
increased by 125 lines relative to the original runtime unit. This modest increase is the explicit
private API and record bookkeeping required to make the ownership boundaries visible; it did not
introduce another lifecycle owner. Large GPU/E2E tests were not split in this pass.

## Detailed file changes

| Path | Change |
|---|---|
| `src/execution/submission_records.hpp` | Added private submission record and storage declaration. |
| `src/execution/submission_records.cpp` | Added bounded record initialization, reusable selection, and identity validation. |
| `src/execution/epoch_history.hpp` | Added private epoch record and history declaration. |
| `src/execution/epoch_history.cpp` | Added bounded history, generation reservation/exhaustion, and lookups. |
| `src/runtime/runtime.cpp` | Replaced nested record/history storage with the two helpers; removed forwarding lookups; left coordination and CUDA lifecycle methods in Runtime. |
| `CMakeLists.txt` | Added the two C++ sources to production and test runtime targets; target names and separation unchanged. |
| `docs/architecture.md` | Updated physical ownership/location description for the two bookkeeping modules. |
| `docs/refactoring/migration-plan.md` | Marked actual PASS 03 scope and verification; retained PASS 04 as test organization. |

No public header, CUDA kernel, dispatcher protocol, test source, test target name, or test
registration was modified. `include/cudmgkrnl/runtime.hpp` has no diff. No tests needed rewriting:
existing GPU and E2E coverage already directly asserts the extracted invariants.

## Verification record

Fresh out-of-tree builds used:

```sh
PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass03-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass03-debug
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass03-debug --output-on-failure

PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass03-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass03-release
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass03-release --output-on-failure

PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass03-prod -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass03-prod
```

Debug and Release builds succeeded. Each CTest run passed 4/4: `cudmgkrnl_e2e_smoke`,
`cudmgkrnl_smoke`, `cudmgkrnl_runtime_host`, and `cudmgkrnl_runtime_gpu`; failed 0, skipped 0.
The GPU target ran on the RTX 3070, so this is physical device coverage, not a skipped or host-only
substitute. The GPU test executable includes transfer uncertainty recovery, startup/drain fault
recovery, host interleavings, bounded activation/drain, sequential epoch transitions and identity
exhaustion, stale/foreign handles, submission generation reuse, buffer pinning, completion
accounting, and shutdown with outstanding work.

The final Release binary passed E2E smoke 2/2, correctness 5/5, and integration 10/10. `--list`
output compared equal to PASS 02, as did the four CTest registrations and order. The C++20
standalone consumer including only `<cudmgkrnl/runtime.hpp>` compiled and linked against the
production static archive and `CUDA::cudart`; it executed successfully. The fresh `BUILD_TESTING=OFF`
configuration built successfully. `nm -C` showed `launch_add_kernel` in the production archive and
no `launch_runtime_buffer_probe`, `launch_probe_kernel`, or `detail::testing` symbols.

The public E2E `stress` and `soak` suites and the GPU executable's optional
`--stress-activation-drain` profile were not run in this pass. They are outside the requested
smoke/correctness/integration profiles; the ordinary GPU lifecycle and fault-injection executable
did run through CTest. No executed test was skipped.

The final Release E2E commands were:

```sh
/tmp/cudmgkrnl-pass03-release/cudmgkrnl_e2e --list
/tmp/cudmgkrnl-pass03-release/cudmgkrnl_e2e --suite smoke
/tmp/cudmgkrnl-pass03-release/cudmgkrnl_e2e --suite correctness
/tmp/cudmgkrnl-pass03-release/cudmgkrnl_e2e --suite integration
```

CTest and public-scenario registration comparison used:

```sh
diff -u <(/tmp/cudmgkrnl-pass02-after-release/cudmgkrnl_e2e --list) \
  <(/tmp/cudmgkrnl-pass03-release/cudmgkrnl_e2e --list)
diff -u <(PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass02-after-release -N | sed '1d') \
  <(PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass03-release -N | sed '1d')
```

### Performance comparison

The existing Release E2E performance suite was run on the same RTX 3070 with seed 12345, 5 warmups,
40 samples, same 262,144-element workload and harness binary version PASS08. Raw JSON/CSV outputs
are in `/tmp/cudmgkrnl-pass03-{before,after}.{json,csv}` and were not added to Git. Selected median
measurements:

| Metric | PASS 02 build median | PASS 03 build median |
|---|---:|---:|
| Ordinary submit call | 1.458 us | 1.507 us |
| Ordinary submit to completion | 0.007117 ms | 0.006580 ms |
| Persistent submit call | 0.377 us | 0.206 us |
| Persistent submit to completion | 0.482754 ms | 0.409209 ms |
| Epoch activation | 0.628761 ms | 0.591435 ms |
| Epoch drain | 0.276088 ms | 0.265250 ms |
| Sequential epoch replacement | 0.899016 ms | 0.855730 ms |

The after sample's persistent completion p95 was 0.621568 ms versus 0.514581 ms before; other
selected medians were within measurement variability and generally lower after. This single pair
does not establish a performance improvement or regression: GPU clocks, temperature, and system
load were not pinned, and several adjacent performance measurements varied. No threshold was
applied. The full Release performance profile passed in both runs. The commands were:

```sh
/tmp/cudmgkrnl-pass02-after-release/cudmgkrnl_e2e --suite performance --warmup 5 --samples 40 \
  --json /tmp/cudmgkrnl-pass03-before.json --csv /tmp/cudmgkrnl-pass03-before.csv
/tmp/cudmgkrnl-pass03-release/cudmgkrnl_e2e --suite performance --warmup 5 --samples 40 \
  --json /tmp/cudmgkrnl-pass03-after.json --csv /tmp/cudmgkrnl-pass03-after.csv
```

Inspection of the full E2E scenario source found that the `host_to_device_upload` timing closure
also allocates an oversized host vector and runs an expected-failure `Runtime::download` on every
warmup and measured sample (`tests/e2e/scenarios.cpp`, `performance`). Consequently, that metric
does not isolate upload latency despite its label. The comparison above does not use that metric
for a performance conclusion; future performance work should move the invalid-download assertion
outside the timed closure in a separately scoped harness correction. This pre-existing measurement
issue does not affect runtime behavior or PASS 03's structural qualification.

The consumer configure was initially attempted with raw `-lcudart` and failed because that linker
name was not on the system search path; the corrected fresh consumer uses CMake's `CUDA::cudart`
target and passed. This was harness setup, not a repository build failure.

## Remaining coupling and unresolved questions

- The Runtime coordinator intentionally remains a large implementation unit. Stream/pool lifetime,
  slot lifecycle, reference pins, submission admission, completion observation, ring transport,
  epoch transitions, and recovery share a real synchronization and failure domain. Moving these
  methods to independent classes would distribute authority or obscure cleanup ordering.
- Allocation slot validation and reclamation remain in `Runtime::Impl`. In particular, the
  allocation readiness `cudaStreamSynchronize` failure path can leave an `allocating` slot and
  logical accounting in place. No safe recovery rule or deterministic test seam exists; preserve
  and separately investigate before any allocation extraction.
- `submit(workload)` continues to use the persistent dispatcher implicitly while an epoch is
  Active. `epoch_status()` remains a cached host snapshot; `status()` and dispatcher stats observe
  persistent completion. These are existing contract choices/ambiguities and were not hardened in
  this structural pass.
- Runtime mutex scope still includes stream synchronization and dispatcher polling. Changing that
  could change the admission fence and lock ordering; it remains outside this decomposition.
- Submission record values are private but mutable by the coordinator through references. The
  helper has no transition methods or completion authority; future changes should keep that rule.
- The existing E2E upload benchmark closure includes an oversized-download rejection on every
  sample, so its reported upload metric is not isolated. This is a measurement concern, not a
  runtime correctness defect; correct it separately before using that metric for comparisons.

No newly discovered correctness defect blocks structural refactoring. The allocation-readiness
failure behavior remains the known unresolved correctness/recovery question described above, and
was deliberately left unchanged.

## PASS 04 recommendation

Proceed with test organization only: split `tests/gpu/runtime_gpu_tests.cpp` by invariant/fault
family and `tests/e2e/scenarios.cpp` by runtime, memory, execution, epoch, and performance scenario
ownership. Keep the existing aggregate executable and stable CTest/E2E names unless a separate
registration change is justified. Move shared fixture/oracle code only when multiple resulting
translation units need it. Preserve all current assertion bodies, seeds, deterministic gates,
fault-only library linkage, production-only E2E linkage, and the existing CTest GPU resource lock.
Do not combine PASS 04 with the allocation readiness investigation or with public contract changes.
