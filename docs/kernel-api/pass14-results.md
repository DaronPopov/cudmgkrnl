# Kernel API PASS 14 results

## Environment and revision

- Start revision: `2733337ee508db667fed08d018a44858c4595941`
- Branch/remote at start: `main`, `origin/main`; both matched the expected revision.
- GPU: NVIDIA GeForce RTX 3070, CUDA 13.4.92. The captured matrix records current SM clock,
  utilization, host load average, driver/runtime versions, policy order, and raw per-process JSON.
- Diagnostic benchmark: Release, device timestamp tracing disabled, 12 iterations per process,
  three process repetitions per case, fixed/adaptive order rotated.
- Existing unstaged deletions in `docs/mapping/` and `docs/testing/` were preserved.

## Concurrency matrix

The benchmark command is documented in `benchmarks/kernel_api/diagnostics/run_pass14_concurrency.py`.
Raw outputs and manifest are under
[`diagnostics/results/pass14/matrix`](diagnostics/results/pass14/matrix/). Each case uses the same
1,048,576-element AddFloat command and verifies all output elements. Wait latency and thread CPU
are per waiter; operation latency is the competing operation's whole call. Values below are the
median of three independently launched process summaries. Per-process p95 is reported only as a
range across three processes; with the harness's nearest-rank quantile and 12 samples, each p95 is
the sample maximum, so it is only an observed upper range and not a stable tail estimate. The
sample count does not support a useful p99 claim.

| Scenario | Policy | Wait p50 (us) | Per-process p95 range (us) | Waiter CPU median (us) | Competing op p50 (us) | Max acquire wait median (us) | Max lock hold median (us) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 waiter | Fixed | 3,526 | 3,563–3,884 | 65 | — | 0.4 | 3,567 |
| 1 waiter | Adaptive | 3,508 | 3,573–3,590 | 79 | — | 0.3 | 3,573 |
| 2 waiters | Fixed | 6,998 | 7,062–7,108 | 73 | — | 7,098 | 7,067 |
| 2 waiters | Adaptive | 7,013 | 7,048–7,084 | 82 | — | 7,089 | 7,047 |
| 4 waiters | Fixed | 13,974 | 14,081–14,124 | 9 | — | 14,110 | 14,027 |
| 4 waiters | Adaptive | 13,965 | 14,033–14,108 | 8 | — | 14,090 | 14,017 |
| Wait + status | Fixed | 3,498 | 3,540–3,569 | 67 | 3,506 | 3,571 | 3,566 |
| Wait + status | Adaptive | 3,510 | 3,543–3,567 | 83 | 3,524 | 3,601 | 3,562 |
| Wait + submit | Fixed | 3,528 | 3,544–3,851 | 65 | 3.3 | 3,515 | 3,584 |
| Wait + submit | Adaptive | 3,777 | 3,560–3,879 | 84 | 3.3 | 14 | 3,877 |
| Wait + drain | Fixed | 3,735 | 3,796–3,855 | 4 | 3,745 | 3,812 | 3,810 |
| Wait + drain | Adaptive | 3,752 | 3,793–3,872 | 4 | 3,756 | 3,798 | 3,796 |

| Scenario | Policy | Confirmed throughput (commands/s) | Process CPU utilization (%) |
|---|---|---:|---:|
| 1 waiter | Fixed | 279 | 20.8 |
| 1 waiter | Adaptive | 282 | 21.0 |
| 2 waiters | Fixed | 283 | 14.0 |
| 2 waiters | Adaptive | 282 | 13.8 |
| 4 waiters | Fixed | 284 | 9.4 |
| 4 waiters | Adaptive | 284 | 9.6 |
| Wait + status | Fixed | 281 | 22.9 |
| Wait + status | Adaptive | 279 | 22.9 |
| Wait + submit | Fixed | 280 | 13.4 |
| Wait + submit | Adaptive | 260 | 13.0 |
| Wait + drain | Fixed | 262 | 23.6 |
| Wait + drain | Adaptive | 261 | 23.4 |

Waiter CPU values are thread CPU microseconds, not elapsed time. Low CPU values in the 4-waiter and
drain cases reflect which worker was measured and time blocked on the mutex; they are not lower
system CPU cost. Process utilization across each short batch was noisy and included setup/verification
and competing threads, so it is retained in raw JSON rather than summarized as a stable CPU
utilization comparison. The benchmark is a long arithmetic command, not a representative tiny-job
latency test. Fixed and adaptive medians overlap within process/run variation here. Adaptive's tiny
resident-job advantage from PASS 09–13 does not generalize to this longer-work case.

`wait + status` exposes head-of-line blocking: the status call's whole-call p50 was around 3.5 ms,
while status calls that began after acquiring the lock were around 0.1 us. `wait + drain` similarly
waited behind the active wait. `wait + submit` demonstrates scheduler-order sensitivity: the submit
call itself returned in about 3.3 us, but fixed's maximum lock acquisition wait was roughly 3.5 ms
while adaptive's was about 14 us across process medians. In some runs the waiter took the mutex
first and blocked submit; in others submit won. The operation latency alone hides this because both
threads start together and the benchmark reports only the submit call. This is temporary
serialization, not a fairness guarantee. The mutex API does not promise FIFO order.

## Tests and sanitizers

- Debug CTest: 41/41 passed, including the controlled GPU interleaving suite and configured
  Compute Sanitizer Memcheck, Racecheck, and Synccheck targets.
- Release CTest: 41/41 passed, including the same configured sanitizer targets.
- Standalone ThreadSanitizer: configured a host reproducer for `is_running()` concurrent with
  `shutdown()` and ran it successfully without a report. Source inspection confirms `admitted` is
  `std::atomic<bool>`, so this test is not evidence for concurrent object destruction safety.
- CUDA Compute Sanitizer checks cover device memory/race/synchronization behavior; they are not a
  host C++ data-race detector. No full-runtime ThreadSanitizer run was performed because the CUDA
  build and mapped/device host paths are not represented reliably by that toolchain.

No repeatable lifecycle failure was observed. Controlled tests cover two distinct waiters, same
handle waiters, wait/status, timeout/completion, submit/drain, submit/epoch boundary, shutdown/wait,
recovery/status, and buffer release before/after verified completion. The completion-race test
waits for the actual published/completed watermark before releasing the timeout path; it does not
assume the timeout means completion.

## Instrumentation and limitations

Only diagnostic builds add mutex timing: each lock uses a timestamp and `try_lock`, relaxed atomic
counters, and an RAII hold timer. The host-only paired control repeatedly called
`Runtime::current_epoch()` on an unstarted Runtime, using production and diagnostic Release
libraries in alternating process order. Across five processes per variant and nine measured
1,000,000-call trials per process, median cost was about 5.23 ns/call in the production library and
71.79 ns/call in the diagnostic library (roughly 66 ns additional per lock on this host). Raw
records are in `diagnostics/results/pass14/lock-overhead.jsonl`; reproduce with
`run_pass14_lock_overhead.py`. This is material for very short locked operations, though small
relative to millisecond-long wait holds. The PASS 14 contention matrix is a diagnostic-build
comparison, not an exact production latency reproduction. Testing builds only record contention
for test assertions. No normal production build has timing counters or a second lock.

Three independent processes per cell provide run-level replication, but only 12 commands per
process. Tail quantiles, many-host fairness, long-duration CPU utilization, non-RTX hardware,
multi-process GPU contention, CUDA clock variability, OS wake-up jitter, and extremely long
resident kernels remain uncertain. The matrix used a single 1M-element arithmetic geometry, so it
does not establish policy behavior for memory-heavy, multi-buffer, or tiny resident commands.
Measurements are host-side and do not claim a device execution speedup.

## Gate summary and recommendation

| Gate | Result |
|---|---|
| A — lock map | Complete; one Runtime mutex, with CUDA waits and observation sleeps held under it |
| B — invariants | Complete; publication, acquire observation, generation checks, retirement, and shutdown ordering documented |
| C — deterministic interleavings | Complete for listed tested cases; exact outcomes are in the audit |
| D — lock contention | Measured in fixed/adaptive diagnostic Release matrix; paired host-only diagnostic overhead measured |
| E — fairness | Temporary head-of-line blocking demonstrated; starvation not established; mutex fairness not promised |
| F — unlock/relock | Feasibility analyzed; not implemented |
| G — Debug/Release and sanitizers | Debug and Release 41/41; configured GPU sanitizer tests included |
| H — architecture change | None; production synchronization and policy defaults unchanged |

**Recommendation:** retain the current mutex architecture pending a bounded lock-lifetime design
with explicit lifetime retention and completion-retirement arbitration. The observed serialization
is real, especially for status, drain, and waiters behind a long wait, but the current evidence
does not justify weakening the single-owner lifecycle model.
