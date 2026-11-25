# Persistent wait unlock results

The Runtime now releases its mutex between persistent completion observations and during sleep/backoff. A submission observation prevents record reuse throughout the call. CUDA/ring access, completion qualification and reference retirement remain serialized. The GPU command ring and public API are unchanged. Ordinary waits, drain and recovery retain their existing blocking lock scope.

## Controlled correctness

A device command hold and `WaitUnlocked` host gate pause a waiter with GPU completion unconfirmed. While it is paused, status returns Executing and a new command is admitted. The test then releases GPU work and completes drain or shutdown before resuming the waiter. The waiter returns Completed without accessing a freed ring or stream. Existing same-handle/distinct waiters, timeout, recovery and shutdown tests remain enabled. One old test was corrected: a competing status call may now return Executing before the waiter completes; after joining the waiter it must return Completed.

## Concurrency measurement

RTX 3070, Release diagnostic binaries, CUDA 13.4, 1,048,576-element AddFloat, 12 iterations/process, three independent processes per policy/scenario, rotated policy order. Existing desktop GPU clients remained active; clocks were not locked. Baseline used a saved existing pre-unlock diagnostic executable; after used the rebuilt current source, including observation-lifetime support. These runs were sequential before/after rather than interleaved builds, so environment drift can affect differences. CPU compilation overlapped parts of the measurement and can also affect host scheduling. All 72 process runs verified outputs successfully. Raw manifests include per-run load/GPU snapshots.

Values are medians across process p50 summaries. This small sample count does not qualify tails. Throughput is confirmed commands/s; this long-command workload does not establish small-command throughput or fairness.

| Scenario | Policy | Wait p50 before/after µs | Competing call p50 before/after µs | Throughput before/after commands/s |
|---|---|---:|---:|---:|
| waiters (1) | fixed | 3657.79 / 3839.79 | 0.00 / 0.00 | 269.29 / 257.91 |
| waiters (1) | adaptive | 3822.05 / 3827.78 | 0.00 / 0.00 | 257.61 / 258.01 |
| waiters (2) | fixed | 7463.18 / 3984.84 | 0.00 / 0.00 | 265.63 / 281.84 |
| waiters (2) | adaptive | 7257.86 / 3968.51 | 0.00 / 0.00 | 267.49 / 280.99 |
| waiters (4) | fixed | 14064.90 / 7671.78 | 0.00 / 0.00 | 281.83 / 279.30 |
| waiters (4) | adaptive | 14074.10 / 7567.35 | 0.00 / 0.00 | 281.97 / 283.90 |
| status (1) | fixed | 3553.02 / 3710.47 | 3565.31 / 162.89 | 276.48 / 265.08 |
| status (1) | adaptive | 3721.11 / 3742.88 | 3754.89 / 202.35 | 261.82 / 254.93 |
| submit (1) | fixed | 3786.28 / 3477.32 | 4.62 / 5.83 | 259.48 / 282.77 |
| submit (1) | adaptive | 3712.19 / 3492.75 | 3.85 / 5.01 | 266.07 / 281.17 |
| drain (1) | fixed | 3767.57 / 4060.88 | 3779.12 / 4057.08 | 259.94 / 242.90 |
| drain (1) | adaptive | 3772.86 / 3907.06 | 3770.83 / 3903.44 | 260.88 / 252.13 |

Status whole-call median decreased substantially, consistent with removing the wait-long exclusion. Multiple waiter latency also decreased, but GPU throughput remains similar in those cases. Drain still performs blocking settlement. Submit call medians did not improve, and start-order sensitivity remains; no universal throughput gain is claimed. Extra mutex acquisitions have a cost and immediate retries do not guarantee fairness.

Reproduce using `benchmarks/kernel_api/diagnostics/run_pass14_concurrency.py --output-dir <directory> --process-repetitions 3`; supply `--binary <saved-baseline>` for the baseline. Raw results are under `diagnostics/results/wait-unlock-before/` and `diagnostics/results/wait-unlock-after/`.

## Short-command check

After full test suites completed, 12 additional output-verified runs used the PASS 13 minimal-d1 and sustained-d8 configurations, three processes/policy with rotated order, tracing/device diagnostics off. No concurrent build or test was running. Values are medians across process summaries.

| Case | Policy | Completion p50 µs | Confirmed commands/s | CPU percent of one core |
|---|---|---:|---:|---:|
| minimal-d1 | fixed | 103.85 | 9137.67 | 4.65 |
| minimal-d1 | adaptive | 12.09 | 79784.30 | 91.75 |
| sustained-d8 | fixed | 106.01 | 73219.80 | 7.93 |
| sustained-d8 | adaptive | 38.13 | 108179.00 | 92.22 |

These are after-change checks, not a controlled paired measurement of mutex acquisition overhead. Adaptive remains faster than fixed for these short-command cases.

## Validation

Final Release CTest: 33/33 passed. Final Debug CTest: 33/33 passed, including configured GPU Memcheck/Racecheck/Synccheck targets. Formatting check and `git diff --check` passed. The first Release run failed the obsolete competing-status terminal-only assertion; it was updated to allow Executing during a concurrent wait, and the full suites then passed. No full-runtime host ThreadSanitizer qualification or fairness guarantee is claimed.
