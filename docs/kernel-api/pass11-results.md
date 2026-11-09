# Kernel API PASS 11 results

## Revision, files and disposition

- Starting revision: `6cb222c77de22582420b7459dcead6b28cea1837`.
- Final revision: recorded in the final report and commit.
- Branch: `main`, tracking `origin/main` at start.
- Implementation: [PASS 11 predictive observation design](pass11-predictive-observation.md).
- Raw results: [`diagnostics/results/pass11/`](diagnostics/results/pass11/) (40 JSON files).
- Reproducer: [`run_pass11_matrix.py`](../../benchmarks/kernel_api/diagnostics/run_pass11_matrix.py).

The pre-existing deletions under `docs/mapping/` and `docs/testing/` were preserved and excluded from the change. The CUDA dispatcher, command protocol, grid barriers, public API and default fixed wait policy did not change. In non-diagnostic/non-testing builds the old fixed/adaptive loop remains the compiled path; predictor state and timing bookkeeping are compiled only for the diagnostic and test runtime variants.

## Required four-policy comparison: tiny resident, depth 1

Release, RTX 3070, `minimal`, n=1, one CTA, depth 1. Latency, CPU and polls summarize 500 commands across 5 independent repetitions; throughput is the median of five repetition rates. p99 is reported for this 500-sample cell.

| Metric | Fixed | Adaptive | Predictive | Disabled control |
|---|---:|---:|---:|---:|
| Median host completion latency | 103.00 us | 8.31 us | 60.95 us | 63.05 us |
| p95 host completion latency | 103.41 us | 64.31 us | 61.63 us | 63.69 us |
| p99 host completion latency | 105.69 us | 67.12 us | 72.52 us | 64.94 us |
| Confirmed throughput median | 10,000/s | 66,758/s | 16,749/s | 15,993/s |
| Polls per command | 1.01 | 49.86 | 1.02 | 1.02 |
| Median thread CPU per command | 1.97 us | 7.91 us | 1.95 us | 2.00 us |
| Observation hit rate | 33.2% | 1.9% | 33.1% | 33.1% |
| Fallback observations | 0 | 0 | 1,006 | 0 |
| Requested sleep per command | 50.40 us | 0.41 us | 8.12 us | 10.20 us |
| Observed sleep per command | 99.85 us | 8.18 us | 59.47 us | 62.71 us |

The controller lookup/update microbenchmark measured about 1.6 ns per pair on this host; this is an isolated estimate, not an end-to-end speedup. “Observation hit rate” is the fraction of completion observations that found the requested ticket complete. Adaptive's lower hit rate reflects many immediate misses; it is not a predictor accuracy score. The predictor's early misses and fallback choices are expected schedule outcomes.

The primary hypothesis was **not met**: predictive median latency was about 7.3 times adaptive's. It reduced CPU time per command by about 75% versus adaptive, with about one poll per command, but requested 8.12 us sleeps were observed as 59.47 us on average. Adaptive remained on the better low-latency, higher-CPU end of this specific tradeoff. Predictive versus the 10 us disabled control differed by only about 2 us median and 0.05 us thread CPU; this small difference is not a robust general win.

## Workload, queue and CTA sensitivity

Each cell below is `median / p95 / p99` host completion latency in microseconds. Main workload/depth/CTA cells have 500 latency samples (100 per repetition x 5). Memory has 100, idle gap 90 and contention 180; p99 is correctly suppressed for those lower sample counts. Throughput, CPU, hit rate, fallback and full repetition summaries are in the raw JSON.

| Cell | Fixed | Adaptive | Predictive | Disabled control |
|---|---:|---:|---:|---:|
| Minimal n=1, depth 8, 1 CTA | 105.12 / 107.48 / 116.13 | 41.88 / 89.01 / 327.16 | 62.65 / 116.04 / 120.44 | 65.02 / 66.84 / 67.88 |
| Arithmetic n=4096, depth 8, 1 CTA | 108.19 / 213.73 / 471.58 | 135.46 / 209.97 / 224.24 | 130.10 / 244.98 / 1,637.93 | 128.32 / 252.88 / 255.46 |
| Memory n=1,048,576, depth 8, 1 CTA | 17,201.7 / 34,996.5 / — | 18,580.8 / 37,509.6 / — | 17,394.4 / 34,814.3 / — | 17,863.6 / 35,070.6 / — |
| Multi8 n=4096, depth 8, 1 CTA | 209.97 / 518.82 / 728.30 | 132.76 / 260.52 / 268.29 | 183.86 / 329.34 / 451.14 | 173.68 / 382.51 / 482.55 |
| Minimal n=1, depth 8, 2 CTAs | 105.69 / 109.36 / 118.24 | 37.83 / 75.96 / 271.42 | 62.64 / 116.81 / 519.17 | 65.36 / 73.92 / 131.51 |
| Minimal n=1, depth 8, 4 CTAs | 106.89 / 114.22 / 151.44 | 38.30 / 87.26 / 282.66 | 64.58 / 120.48 / 379.90 | 65.09 / 74.78 / 497.35 |
| Minimal n=1, depth 1, idle gap 1 ms | 104.45 / 111.56 / — | 64.35 / 399.58 / — | 61.72 / 75.44 / — | 68.75 / 323.92 / — |
| Sustained minimal n=1, depth 8, 6,000 commands | 106.17 / 119.41 / 366.48 | 38.35 / 85.54 / 315.12 | 63.11 / 121.09 / 305.75 | 65.14 / 68.21 / 128.43 |
| Contended minimal n=1, depth 1, 180 commands | 116.79 / 123.00 / — | 17.20 / 54.40 / — | 75.62 / 82.46 / — | 77.57 / 83.53 / — |

The controlled 10 us arm is useful for isolating the predictor but is not a previous production mode. It generally matched or beat predictive tails at depth 8. Predictive mode was competitive with that control in a few medians, including idle-gap and Multi8 cases, while showing variable p95/p99 and no consistent throughput/CPU improvement across workloads. Large-memory results were similar within run variance; predictive used 74.91 polls/command versus 72.98 for the disabled control and 43.56 fixed, with median thread CPU 132.08 us versus 135.60 and 82.07 respectively. These differences do not establish a stable win.

In the contention case the competing status-call median/p95 was 61.14/62.99 us under predictive, 63.20/64.43 us under disabled, 103.18/103.83 us under fixed and 0.29/4.66 us under adaptive. The runtime's diagnostic mutex-contention counts were 110, 110, 121 and 72 respectively. These results are sensitive to which thread obtains the Runtime mutex first; they are a contention probe, not a stable service-level benchmark.

## Correctness and test qualification

Builds completed with CUDA 13.4.92, GCC 15.2.0 and architecture 86.

- Debug: all 41/41 configured CTest targets passed.
- Release: all 41/41 configured CTest targets passed.
- Memcheck, Racecheck and Synccheck: passed for existing kernel API, stress, resident fault, resident probe, external API and diagnostic paths in both configurations.
- New predictor unit test: passed in Debug and Release.
- New predictive 1,100-ticket ring-reuse test: passed in Debug and Release.
- Predictive resident fault qualification: the test-only selection hook exercised held-worker completion, timeout, drain timeout, query failure, failed recovery synchronization, retained resources, retry, output correctness and retirement.
- Benchmark matrix: 40/40 commands completed with output verification passed. Diagnostic device timestamps were disabled for these policy comparisons.
- `git diff --check`: run before commit.

No CUDA dispatcher barrier, completion publication, command ABI, public API or default runtime policy changed. The predictor has no authority to modify submission state, release pins, qualify an epoch or decide dispatcher exit.

## Limitations and conclusion

GPU clocks were not locked; sampled clocks ranged from about 210 to 525 MHz during the session. Desktop graphics processes remained active and GPU utilization varied. The host wait measurements include Linux thread scheduling and `sleep_for` overshoot. The 1 ms idle gap used three repetitions of 30 measured commands and has no p99. The optional contention cell has three repetitions. The isolated predictor CPU estimate uses thread CPU accounting and is not instrumentation on each poll. No new device execution timing was collected, and no device-speed claim is made.

Predictive polling is **not ready for a production default or broader runtime integration**. The first controller is safe and qualified, and demonstrates a bounded host-only mechanism, but it does not approach adaptive p50 latency under the measured host scheduler. It shows one promising idle-gap comparison against the disabled schedule, not a repeatable multi-class win.

## PASS 12 recommendation

Do not add production policy selection or change defaults. If continued, keep PASS 12 to one controlled experiment: train a fixed-size counter from interval-censored successful observation windows across commands, using host submission age and a bounded fallback, then compare against this PASS 11 controller, fixed, adaptive and disabled schedules on a less loaded host and the same idle/depth matrix. Retain the single `observe_persistent()` completion path and rerun Debug/Release plus recovery and sanitizer coverage. Stop predictive development if it cannot beat the disabled control beyond run-to-run spread while reducing thread CPU, or if it still cannot approach adaptive tails on the target host.
