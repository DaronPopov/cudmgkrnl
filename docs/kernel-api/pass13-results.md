# Kernel API PASS 13 results

## Revision and decision

- Starting revision: `d9b65e0ed7ffe55c9feea8229e32b879ca43dda2`, on `main` matching `origin/main`.
- The pre-existing unstaged deletions under `docs/mapping/` and `docs/testing/` are preserved.
- **Default decision:** fixed 50 microsecond waiting remains the compatibility default because the evidence does not fully qualify sustained process CPU utilization, multiple waiters, and concurrent submission latency. Adaptive is now documented as the recommended low-latency opt-in policy.

See [the architecture contract](pass13-adaptive-observation-architecture.md) for scheduling, verification, retirement, predictor isolation, and tradeoffs.

## Implementation

The adaptive cadence state was consolidated into one private, per-wait helper used by production and diagnostic scheduling paths. It preserves 64 immediate observations followed by the original 1, 2, 4, 8, 16, 32, and capped 50 microsecond sequence. The helper only returns a delay; every subsequent check still goes through the existing completion watermark acquisition and record qualification. No public API, dispatcher, command ABI, barriers, timeout, or recovery behavior changed.

Predictive selection remains limited to diagnostic/test builds. The production configuration still exposes only fixed and adaptive policies, and the ordinary runtime object has no predictor table/state.

## Performance and concurrency evidence

PASS 09 and PASS 12 provide the pre-change same-build measurement baseline:

| Case | Policy | Median host completion | Thread CPU / command | Polls / command |
|---|---|---:|---:|---:|
| Minimal depth 1, PASS 12 | Fixed | 104.46 us | 3.06 us | 1.09 |
| Minimal depth 1, PASS 12 | Adaptive | 7.81 us | 7.43 us | 49.23 |

PASS 12 also measured a contending `status()` p50 of 103.55 us with fixed and 0.75 us with adaptive for minimal depth-1 work. These figures show the short-work latency and lock-occupancy benefits of adaptive under the measured single contender, alongside its greater polling/CPU cost. They do not establish sustained CPU utilization or fairness with multiple waiters. PASS 13 same-build results will be recorded below with raw data under `diagnostics/results/pass13/`.

### PASS 13 matrix

The Release matrix used three independent processes per policy/workload with fixed/adaptive order rotated. Device timestamps were disabled, outputs verified, and correctness passed in all 48 runs. Values below are medians across the three process summaries. Process CPU utilization is process CPU time divided by elapsed time, expressed as a percentage of one core; it may exceed 100% where the status contender runs concurrently. Thread CPU is the waiting thread's median CPU per command. p99 is suppressed for memory because each process collected only 100 commands.

| Workload | Policy | p50 / p95 / p99 latency (us) | Throughput / s | Thread CPU / command (us) | Process CPU (%) | Polls / command | Competing status p50 (us) |
|---|---|---:|---:|---:|---:|---:|---:|
| Minimal d1 | Fixed | 103.19 / 103.73 / 107.02 | 10,000 | 2.13 | 2.8 | 1.00 | — |
| Minimal d1 | Adaptive | 8.08 / 63.93 / 64.26 | 71,913 | 7.69 | 62.9 | 49.31 | — |
| Minimal d8 | Fixed | 105.60 / 106.64 / 107.80 | 71,237 | 0.30 | 7.0 | 0.13 | — |
| Minimal d8 | Adaptive | 38.04 / 73.43 / 93.43 | 121,147 | 7.61 | 93.6 | 42.11 | — |
| Arithmetic d8 | Fixed | 107.38 / 209.59 / 213.14 | 37,929 | 0.31 | 4.7 | 0.25 | — |
| Arithmetic d8 | Adaptive | 135.76 / 211.51 / 220.00 | 37,413 | 7.84 | 25.7 | 34.24 | — |
| Memory d8 | Fixed | 17,385 / 34,712 / — | 230 | 76.88 | 1.8 | 43.43 | — |
| Memory d8 | Adaptive | 17,386 / 34,714 / — | 230 | 88.40 | 2.1 | 109.50 | — |
| Multi-buffer d8 | Fixed | 208.15 / 311.57 / 312.26 | 25,719 | 0.32 | 4.0 | 0.38 | — |
| Multi-buffer d8 | Adaptive | 132.55 / 266.06 / 268.91 | 30,063 | 10.84 | 23.2 | 37.48 | — |
| Sustained minimal d8 | Fixed | 105.64 / 106.75 / 110.29 | 74,331 | 0.30 | 7.3 | 0.13 | — |
| Sustained minimal d8 | Adaptive | 38.11 / 67.20 / 92.08 | 122,351 | 7.62 | 92.9 | 41.68 | — |
| Idle-gap d1 | Fixed | 103.64 / 108.25 / 112.44 | 845 | 2.46 | 0.7 | 1.00 | — |
| Idle-gap d1 | Adaptive | 10.23 / 64.46 / 65.40 | 921 | 9.31 | 1.3 | 49.10 | — |
| Contended status d1 | Fixed | 117.52 / 121.01 / 127.09 | 11,087 | 3.30 | 26.4 | 0.72 | 103.57 |
| Contended status d1 | Adaptive | 17.53 / 20.80 / 57.43 | 56,186 | 2.63 | 123.1 | 8.96 | 0.71 |

Across processes, minimal d1 p50 ranges were 103.13–103.25 us fixed and 7.78–8.08 us adaptive. Adaptive's minimal d1 p99 remains roughly 64 us despite the low median, showing scheduler/tail effects persist. In arithmetic d8 it had worse median with similar p95 and slightly lower throughput. Memory d8 latency and throughput were indistinguishable at this resolution, while adaptive used more host CPU and polls. Multi-buffer d8 favored adaptive on p50 and throughput with a CPU cost. Under sustained minimal d8, adaptive roughly halved p50 and increased throughput, with process CPU near one full core. The idle-gap run shows low whole-process CPU in both policies, though adaptive's per-command thread CPU is higher.

The diagnostic mutex totals per process reflect all instrumented runtime calls during the measured repetitions, not per-command service time. For minimal d1, median total waiter hold was 49.68 ms fixed versus 6.98 ms adaptive; uncontended acquisition wait totals were about 0.02 ms in both. For the sustained depth-8 case, hold totals were 76.64 ms fixed and 45.29 ms adaptive. In the one-status-contender case, acquisition-wait totals were 36.24 ms fixed versus 0.95 ms adaptive, and hold totals were 36.71 versus 1.09 ms. The competing `status()` median/p95 for the latter was 103.57/104.21 us fixed and 0.71/5.08 us adaptive (medians across three process summaries; see raw JSON for run dispersion). No concurrent submission timing or multi-waiter fairness claim is made.

For minimal d1, requested/observed sleep per command was 50.00/98.86 us fixed and 0.12/6.08 us adaptive. Memory d8 requested/observed sleep was 2,171.5/4,329.3 us fixed and 2,038/4,325.1 us adaptive; its long GPU work dominates host-observed completion latency. In the contended d1 case, fixed requested 35.8 us and observed 72.6 us per command, whereas the adaptive schedule made no sleep request in the measured wait path. Values are across-process medians; raw per-run totals remain available.

These results support adaptive for latency-sensitive short resident commands when dedicating host CPU is acceptable. They do not support changing the general default: adaptive consumed about 84% and 94% of one core in minimal depth 1 and sustained depth 8, respectively; arithmetic work regressed at p50; memory work saw no useful latency gain. The status contention cell shows lower lock blocking for one contender because adaptive sleeps less, but it does not qualify multiple waiters, fairness, or submission latency.

Process CPU utilization was sampled with `CLOCK_PROCESS_CPUTIME_ID` at repetition boundaries; waiting-thread CPU uses `CLOCK_THREAD_CPUTIME_ID` around each wait. This Linux-specific instrumentation adds only two process clock reads per repetition. Results are host-side and include contender thread CPU where enabled. GPU clocks were not locked; the desktop GPU clients remained active. No device execution speedup is inferred.

The runner recorded `nvidia-smi` and host load averages before each process. GPU utilization ranged from 0–100%, SM clocks from 210–1,935 MHz, and memory clocks from 405–7,001 MHz; 1/5/15-minute load averages ranged 0.05–0.21 / 0.30–0.33 / 0.36–0.37. These snapshots are not time-correlated with individual command samples and show that GPU activity varied during the matrix. The small-work policy gap repeated across all three processes, but large-work differences should be interpreted with that environmental variability in mind.

## Qualification

- Debug and Release builds passed.
- Debug CTest: 41/41 passed; Release CTest: 41/41 passed.
- Both configured suites include Memcheck, Racecheck, and Synccheck for kernel API, stress, resident fault/probe, external API, and diagnostic paths; all passed.
- The deterministic observation-controller test now checks all 64 immediate decisions and the full capped 1, 2, 4, 8, 16, 32, 50, 50 microsecond backoff sequence.
- All 48 Release benchmark processes passed output verification.
- `git diff --check` is run before commit.

## Open limits and next pass

The default remains fixed until adaptive's CPU cost and caller fairness are characterized under sustained load, multiple waiters, concurrent submission, and buffer operations. `Runtime::wait()` still holds the runtime mutex across observations and sleeps. Concurrent submission and multiple simultaneous waiters were not separately benchmarked; a submission would alter queue occupancy, and the existing harness lacks a controlled isolating scenario. The next pass should be a narrowly scoped concurrency measurement/design pass; it should not change lock scope without proving ticket/epoch/generation validation, reference retention, retirement serialization, and timeout/drain/recovery behavior under interleaving.
