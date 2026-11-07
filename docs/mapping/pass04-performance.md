# MAPPER PASS 04 performance report

## Environment

The inspected machine is an NVIDIA GeForce RTX 3070 (compute capability 8.6, 46 SMs), driver
615.71.09, CUDA toolkit/compiler 13.4.3 / NVCC 13.4.92, GCC 15.2.0, and CMake 4.2.3. The active
GPU state was 100% utilization at 55 C and 70 W, with 575 MiB in use. The compute process list
showed PID 53561, an existing `cudmgkrnl_runtime_gpu_tests` process from
`/tmp/cudmgkrnl-mapper-pass01`, running 3 h 47 min and consuming 100% of a host CPU. It was not
terminated, suspended, or modified. Other desktop GPU processes were also active.

This is a shared-device observation only. The existing PASS 03 Release benchmark was run once in
this environment; it is not an isolated performance run. The test process may be stuck or
intentionally held; its owner was not inferred and it was left undisturbed.

## Historical baseline (PASS 03; not reproduced)

The table below carries forward the PASS 03 report solely as historical context. It used a Release
build and two repeated sweeps under another active GPU compute process. Values are median
Runtime-observed submit-to-completion milliseconds for SAXPY; they include admission, command
dispatch, and host completion observation, not GPU-only execution time.

| Elements | Ordinary CUDA | 1 CTA | 2 CTAs | 4 CTAs | 8 CTAs |
|---:|---:|---:|---:|---:|---:|
| 128 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 8,192 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 65,536 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 262,144 | 2.256 | 0.340 | 0.205 | 0.103 | 0.103 |
| 1,048,576 | 2.288 | 4.913 | 3.591 | 0.705 | 0.409 |
| 4,194,304 | 2.381 | 22.385 | 10.345 | 5.062 | 3.693 |
| 16,777,216 | 2.751 | 88.499 | 44.203 | 22.398 | 12.205 |

At 16,777,216 elements, the historical 8-CTA observation corresponds to 16.5 logical GB/s
(12 logical bytes per element). This is not measured DRAM bandwidth. Ordinary CUDA was faster at
4,194,304 and 16,777,216 elements in that experiment. PASS 03 had only 12 samples per size, with
tail outliers, so it does not establish stable p95/p99 or an isolated-device crossover point.

PASS 03 host polling historical observations were approximately 103 us median / 2 us process CPU
for fixed 50 us sleep, 6.5 us / 6.5 us for tight polling, and 11-63 us / 11 us for adaptive.
Requested 1/5/10 us OS sleeps overslept to roughly 53/57/62 us. The device idle sweep of 0/100/1000/
10000 cycles had similar medians around 7 us; 10000 cycles showed worse upper-tail observations.
Idle power was not attributable. See [PASS 03 performance](pass03-performance.md) for method and
limits.

## PASS 04 shared-device run

The unchanged Release `cudmgkrnl_pass03_benchmark` completed the fixed 1/2/4/8 CTA sweep and its
wait-policy/device-backoff comparisons. Its per-size statistics use 12 measured commands after
warmup. The following are host-observed submit-to-completion medians in milliseconds, not isolated
device execution times:

| Elements | Ordinary | 1 CTA | 2 CTAs | 4 CTAs | 8 CTAs |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 1,048,576 | 2.287 | 5.102 | 3.602 | 0.716 | 0.410 |
| 16,777,216 | 2.752 | 88.106 | 44.103 | 22.306 | 12.205 |

At 16M, resident scaling is approximately 7.22x from one to eight CTAs (about 90% efficiency
relative to ideal linear 8x scaling), based on these host-observed medians. Corresponding logical
traffic rates are 2.29, 4.56, 9.03, and 16.50 GB/s. This is one contested run, not clean device
scaling. At 1M, 8 CTAs measured 0.410 ms versus 2.287 ms ordinary, but p95 was 2.692 ms; 4 CTAs
had a 0.716 ms median and 3.102 ms p95. The noisy tails and 12-sample population do not establish a
reliable crossover. Ordinary CUDA remained faster at 4M and 16M.

The 8,192-element batch sweep (32 commands per batch, 8 rounds) reported 13,498 commands/s for
ordinary, then 28,443 / 44,985 / 51,232 / 54,699 commands/s for resident 1/2/4/8 CTAs. This is one
measurement per configuration under contention. Each resident sweep reported one dispatcher launch
and 406 published/completed commands.

Host wait observations in the same run: fixed Runtime wait 0.1027 ms p50, 2.14 us process CPU p50,
one observed poll, 50 us requested / 102 us observed sleep, and 2.275 ms p99; tight polling 6.79 us
p50, 6.79 us CPU, 471 polls, and 19 us p99. Requested 1/5/10 us sleeps were observed around
53/57/62 us p50, with maxima from 2.42 to 2.82 ms. Status adaptive measured 55.4 us p50, 2.83 us
CPU, 65 polls; Runtime adaptive measured 62.4 us p50, 10.9 us CPU, 65 polls. Device idle settings
0/100/1000 cycles had about 7.0 us p50 and 10-11 us p95; 10000 cycles had 20.4 us p95. The latter
may be scheduling noise. Idle power was not measured or attributed.

The concise representative results are in
[`pass04-shared-summary.csv`](pass04-shared-summary.csv). It contains summary statistics, not
individual command samples; the existing harness does not export per-sample data.

### Not measured

- CTA counts 16, 32, 46, 64, and the occupancy-derived maximum. The launcher validates the
  cooperative occupancy bound, but this benchmark did not query and sweep it.
- AddFloat and clamped affine; only SAXPY was in the benchmark sweep.
- No-op dispatch, device-stage timestamps, grid-barrier duration, GPU-only resident command time,
  multiple-waiter behavior, idle power, or clean CPU comparison.
- Hundreds of small-command samples, randomized order, per-sample CSV/JSON, and plots.
- No optimization or before/after comparison.

The existing `tests/mapping/pass03_benchmark.cpp` is the starting harness, but it hardcodes CTA
counts 1/2/4/8, a fixed size sweep, and stdout summaries. A proper PASS 04 run should add a
parameterized runner or a separate entry point that records individual samples, config and toolchain
metadata, admission/completion wall time, process CPU time, and accepted/rejected occupancy-derived
CTA counts. It should include randomized configuration order and 300+ measured small-command
samples, with correctness checks outside timed intervals. For finite ordinary kernels, CUDA events
can measure device duration; for in-resident individual commands, timestamps must be recorded and
interpreted inside the dispatcher or excluded from GPU-only claims.

## Interpretation

The shared PASS 04 run closely reproduces PASS 03's 1/2/4/8 medians and host wait-policy results, but
the shared GPU prevents clean attribution. No scaling claim beyond eight CTAs is available. The
current environment does not support qualification for GPU isolation, multi-operation baseline,
synchronization cost, or power/CPU tradeoffs. Re-run after a clean GPU window is available; do not
terminate the active process as part of this work.
