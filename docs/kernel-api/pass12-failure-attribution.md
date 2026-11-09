# PASS 12 — Predictive Observation Failure Attribution

## Scope and source boundary

PASS 12 started from `f4d9df415109c25e7eff8cd2b838a02ce5e5a2c4`, on `main` equal to `origin/main`. The existing unstaged deletions under `docs/mapping/` and `docs/testing/` were preserved. This pass adds diagnostic-only host timing and decision records; it does not change the CUDA dispatcher, barriers, command ABI, public wait defaults, counter thresholds, counter updates, or completion authority.

Measurements used a Linux host, NVIDIA GeForce RTX 3070 (sm_86), CUDA 13.4 and Release benchmark build. GPU clocks were not locked; sampled clock states ranged from 210 MHz at idle to 1,950 MHz under active work. The desktop compositor, editor and another graphics process remained present. Run-to-run latency spread therefore includes host scheduling and device-clock variability.

The source path is `Runtime::wait()` in `src/runtime/runtime.cpp`. It locks the runtime mutex before validating the handle and retains that lock through persistent observations, stream queries, policy choice, every `sleep_for`, and return. Each observation still calls `observe_persistent()`, whose system-scope acquire load of `completed` and record ticket, epoch and generation checks remain the only resident completion authority. A hit can retire records and pins only through that existing method.

Within one `wait()`, the code performs an initial observation, then enters the pending loop and performs another observation before selecting a delay. Thus a fast command can produce two closely spaced misses before its first policy-selected sleep. The predictor's elapsed-time bucket is measured from its internal wait start after mutex acquisition and handle checks; submission age is not an input. The four table entries are shared across waits within an epoch, while elapsed time restarts for every wait. `begin_epoch()` resets the table.

## Reproduction before instrumentation changes

Before changing the trace path, the existing PASS 11 Release benchmark was run in three independent processes per policy, with the policy order rotated. Each process measured 500 minimal-work depth-1 commands (100 commands × 5 repetitions), verified output and had device timestamp diagnostics off. Raw files are in [`baseline-reproduction/`](diagnostics/results/pass12/baseline-reproduction/).

| Policy | Median host latency across processes | Process median range | Median thread CPU/command | Median polls/command | Median requested / observed sleep per command |
|---|---:|---:|---:|---:|---:|
| Fixed | 104.46 us | 103.46–104.57 us | 3.06 us | 1.09 | 54.6 / 109.9 us |
| Adaptive | 7.81 us | 7.80–8.13 us | 7.43 us | 49.23 | 0.12 / 6.02 us |
| Predictive | 61.38 us | 61.12–62.31 us | 2.30 us | 1.07 | 8.34 / 63.45 us |
| Disabled control | 63.39 us | 63.25–63.79 us | 2.31 us | 1.03 | 10.28 / 62.78 us |

The median ordering and gap reproduce PASS 11. Per-process p50 was stable, but tails were noisy: predictive p99 ranged about 208–305 us and disabled p99 about 75–253 us. Those tail spikes are much larger than the roughly 2 us predictive/control median gap. The four-arm reproduction used the existing diagnostic runtime with tracing off; it is not a claim about an entirely uninstrumented production binary.

### Observations

The predictive policy repeatedly requests about 8 us of sleep while the runtime records roughly 62–65 us observed sleep in these process runs. Adaptive has about 49 polls per command and returns near 8 us median; fixed and disabled have about one poll. Predictive and disabled have nearly identical poll counts and thread CPU time.

### Hypotheses before isolation

The leading hypotheses were that the predictor selected an unhelpful interval, Linux woke the host thread later than requested, selected observation times biased the predictor's training data, the runtime mutex serialized competing calls, or GPU/host variation obscured a smaller predictor effect. PASS 11 measurements alone could not assign the whole difference to any one of these.

### Causal evidence

The host-only sleep probe has no GPU/runtime dependency and shows the same approximately 52 us overshoot as the runtime's 8 us requested delay. At the decision level, the predictor chooses the 8 us fallback for 99.15% of recorded decisions. Together these establish that the current predictor usually acts as an 8 us fixed waiter and that the host sleep path adds the dominant tiny-work latency floor. The optional contention probe shows that this same sleep also holds the runtime mutex and delays `status()`.

### Unresolved explanations

The measurements do not distinguish Linux timer expiry granularity from scheduler dispatch delay. There is no correlated host/device clock or per-command device timestamp here, so exact GPU completion time and the precise portion of the observed interval spent in GPU work are unknown. GPU clock changes and host scheduling explain some tail variation, but their per-command shares remain unmeasured.

## Decision-level audit

The benchmark can opt into a fixed 8,192-record trace. Records are appended in memory under the Runtime mutex and written only after measurement. Each record includes ticket, epoch generation, record generation, host submission-to-wait age, elapsed time from `wait()` entry and from the predictor's internal start, observation interval, wake-to-next-observation interval, counter bucket and values, recommendation, requested and actual sleep, completion visibility and completion-observation-to-return time. Trace storage reports overflow instead of growing. Decision, update, lock and trace instrumentation is diagnostic-only.

Three independent trace-on runs each covered 500 minimal depth-1 commands. Together they captured 4,532 observations and 1,532 policy decisions; no trace records were dropped. The raw per-observation JSONL sidecars and aggregate are in [`trace-overhead/`](diagnostics/results/pass12/trace-overhead/) and [`predictor-trace-summary.json`](diagnostics/results/pass12/predictor-trace-summary.json).

| Signal | Measured distribution |
|---|---:|
| Observations per command | 3 for 1,493/1,500 commands; 1–17 for the remaining 7 |
| Decision: strongly-not-ready counter → 8 us | 1,519/1,532 (99.15%) |
| Decision: weakly-not-ready → 4 us | 6/1,532 |
| Decision: weakly-ready → 1 us | 7/1,532 |
| Bucket 0 observations | 2,999; all misses; 2,996 were already counter 0 and remained there |
| Bucket 3 observations | 1,457; 1,426 hits, commonly saturating counter 3 |
| Requested / actual sleep for positive decisions | 8.0 / 59.95 us median |
| Last miss to first visible completion | 60.28 us median; 60.59 us p95; 61.29 us p99 |
| Predictor update plus decision | 26 ns median; 29 ns p95; 64 ns p99 |
| Wake return to next observation start | 16 ns median; 18 ns p95 |

For the short depth-1 workload, this behaves almost entirely like a fixed 8 us wait. The initial observation misses and moves bucket 0 from 1 to 0. The loop's second, immediate observation misses again; it chooses the 8 us fallback. The host actually sleeps about 60 us. The completion observation occurs in bucket 3 and advances that bucket toward ready, but the wait returns on that hit, before a subsequent delay decision can use bucket 3. After the first command, bucket 0 stays at 0 and repeats the same choice. The predictor is accumulating state, but its useful late-hit state is usually not consulted.

The depth-8 trace shows a different queue-age regime. Of 500 commands, 391 (78.2%) were already complete at the first host observation. The median submit-to-wait age was 62.68 us (p95 105.70 us). Among the 109 first-observation misses, the host observation interval to the first hit was 56.49 us median. This is evidence that “elapsed time since `wait()` entry” does not have the same meaning as command age at depth 8. Those 109 commands produced 119 decisions: 8 us 46 times, 4 us 71 times and 1 us twice; the first-observation hits returned before making a policy decision. See [`depth8-trace-summary.json`](diagnostics/results/pass12/depth8-trace-summary.json).

Focused traces across workload classes show that the policy changes state when elapsed-time buckets receive different hit/miss sequences, but its decisions still collapse to one fallback for several classes. Arithmetic depth 8 made 255 decisions, all 8 us; memory depth 8 made 7,645 decisions, all 8 us; idle-gap depth 1 chose 8 us 524/548 times; contended depth 1 chose 8 us 320/330 times. Sustained depth 8 was more mixed (349 8 us, 758 4 us and 6 1 us among the captured 1,113 decisions), but the fixed trace buffer filled at 8,192 rows and dropped 51 later observations. These differences follow elapsed bucket outcomes and queue timing; no workload-class feature exists in the predictor. The per-workload trace counts are in [`workload-predictor-trace-summary.json`](diagnostics/results/pass12/workload-predictor-trace-summary.json).

The diagnostic `Runtime::Impl` reserves 8,192 records of 112 bytes each (896 KiB) for this trace, plus small counters. The storage is compiled only for `CUDMGKRNL_DIAGNOSTICS`; trace-disabled runs retain the bounded storage but do not write records. Trace-on output is serialized after the timed workload.

These traces report observation outcomes, not exact device completion times. Completion may occur anywhere in the interval between the last host acquire observation that does not cover the ticket and the first acquire observation that does. Host timestamps cannot be subtracted from device timestamps here. Observation-selected training also censors the data: a visible hit ends the wait, while misses drive most of the subsequent decisions. PASS 12 measured that information loss; it did not replace the predictor or introduce interval-censored training.

## Sleep scheduling isolation

`host_sleep_probe.cpp` uses the same `steady_clock` plus `sleep_for` pattern without initializing CUDA or calling Runtime. It ran three separate processes for each host-only condition, 200 samples per request and process, for requests of 1, 2, 4, 8, 10, 25 and 50 us. Conditions were no competing CPU thread, one busy CPU worker, GPU work active, and GPU work active with the busy CPU worker. GPU-active probes overlapped a verified memory-heavy persistent benchmark; NVIDIA telemetry sampled 100% GPU utilization during the active interval. Per-request results and GPU telemetry are in [`host-sleep/`](diagnostics/results/pass12/host-sleep/); the aggregate is [`host-sleep-summary.json`](diagnostics/results/pass12/host-sleep-summary.json).

Values below are median observed sleep followed by p99 overshoot, each medianed across three independent processes. The first two columns are CPU-only idle and CPU-only with a competing busy worker; the second pair repeats those conditions during active GPU work. The benchmark session sampled `/proc/loadavg` from roughly 0.20/0.37/0.72 to 0.99/1.15/1.30 (1/5/15-minute averages); desktop compositor and editor GPU clients remained active. GPU idle sampling ranged from 210 MHz P8 to 1,905 MHz, depending on when queried; during active memory runs telemetry recorded 1,950 MHz and 100% utilization. Clocks were not locked.

| Requested | CPU idle | CPU busy | GPU active | GPU active + CPU busy |
|---:|---:|---:|---:|---:|
| 1 us | 52.99 / 52.63 us | 53.07 / 59.00 us | 52.99 / 56.47 us | 53.06 / 58.07 us |
| 2 us | 54.02 / 54.55 us | 54.13 / 59.86 us | 53.96 / 52.29 us | 54.24 / 66.88 us |
| 4 us | 55.98 / 53.00 us | 56.04 / 57.98 us | 55.94 / 52.93 us | 56.07 / 52.86 us |
| 8 us | 60.01 / 54.30 us | 59.98 / 54.41 us | 59.99 / 55.01 us | 60.05 / 54.31 us |
| 10 us | 61.98 / 54.72 us | 61.98 / 53.24 us | 61.94 / 52.72 us | 62.03 / 53.38 us |
| 25 us | 76.97 / 54.11 us | 77.02 / 58.71 us | 76.97 / 55.00 us | 77.03 / 52.99 us |
| 50 us | 101.97 / 55.32 us | 101.97 / 52.57 us | 101.99 / 52.63 us | 102.03 / 54.57 us |

The median overshoot is about 52 us across request sizes and conditions. The 8 us isolated probe returns in about 60 us, essentially matching the runtime's 59.95 us traced median and PASS 11's 59.47 us mean observed sleep. A second busy host thread or active GPU work did not materially shift the median; it widened some p99s. The sleeping thread used roughly 1.4–1.95 us of CPU per sleep. This confirms the host `sleep_for` wake-up floor as the dominant obstacle for tiny resident work on this host. It does not identify whether the exact floor comes from Linux timer granularity, scheduler dispatch or both.

## Trace perturbation

Trace-disabled and trace-enabled predictive runs each used three independent processes and the same 500-command minimal depth-1 settings. Across runs, trace-off p50 medianed 61.17 us and thread CPU 2.09 us/command; trace-on p50 medianed 61.38 us and CPU 2.30 us/command. Both modes averaged about 1.02 observations per command, and their p95/p99 ranges overlap. Thus the bounded record writes add about 0.21 us to these per-command medians in this sample, mostly visible in host thread CPU, but do not change the selected schedule or observation count. The decision timer and the table copy are only used when tracing is enabled. The diagnostic counters and mutex timers remain enabled in both arms. The six raw runs are in [`trace-overhead/`](diagnostics/results/pass12/trace-overhead/).

## Mutex and contention attribution

Source inspection confirms the wait thread sleeps while holding `Runtime::Impl::mutex`. `status()` takes the same mutex and calls `observe_persistent()` under it. Diagnostic timing counts lock acquisition wait for calls using the instrumented lock helper and sums hold time in `wait()` and `status()`; it adds no lock. The contender benchmark starts one `status(handle)` call alongside each measured `wait()` and records its call latency.

In the three-process depth-1 contended matrix, median competing-status latency was 103.55 us with fixed, 0.75 us with adaptive, 61.62 us with predictive and 63.59 us with disabled. Corresponding command p50s were 117.39, 17.53, 75.18 and 77.60 us. In representative per-process traces, aggregate lock-acquisition waits were 36.7 ms fixed, 1.0 ms adaptive, 20.0 ms predictive and 22.7 ms disabled over 500 command waits plus contender/status and submission activity. Hold time similarly followed the length of sleep. The close predictive/control status latencies and their common roughly 60 us wait indicate lock hold duration from sleeping is the main difference; acquisition order explains some run spread. The very short adaptive status calls happen between its frequent immediate observations, because it does not sleep for the scheduler floor as often.

Competing submission latency was not measured separately. A concurrently admitted submission would add device commands and alter the queue under study; the status probe isolates lock blocking without changing the measured command sequence. This remains an unmeasured contention case.

## Four-policy workload and depth sensitivity

`run_pass12_matrix.py` ran 84 verified Release processes: three independent processes per policy and workload, with each policy order rotated. Each run had device timestamps off, output verification on, and no predictor trace. Raw JSON and the order manifest are under [`matrix/`](diagnostics/results/pass12/matrix/); [`matrix-summary.json`](diagnostics/results/pass12/matrix-summary.json) reports medians across process-level medians. Main cells have 500 command samples per process; memory cells have 100. p99 is omitted for memory because its sample count is below 500.

Each entry is median / p95 / p99 host command latency in microseconds; these are medians of the three process summaries.

| Workload | Fixed | Adaptive | Predictive | Disabled control |
|---|---:|---:|---:|---:|
| Minimal, depth 1 | 103.17 / 103.87 / 111.91 | 7.82 / 64.23 / 64.75 | 61.21 / 61.74 / 62.77 | 63.16 / 63.95 / 72.16 |
| Minimal, depth 8 | 105.59 / 106.70 / 108.30 | 38.05 / 66.73 / 73.71 | 62.95 / 116.95 / 120.91 | 65.66 / 67.13 / 108.40 |
| Arithmetic n=4096, depth 8 | 106.34 / 209.38 / 211.72 | 138.44 / 210.56 / 242.90 | 124.14 / 246.13 / 247.50 | 128.19 / 229.69 / 254.29 |
| Memory n=1,048,576, depth 8 | 17,303 / 35,200 / — | 17,304 / 35,201 / — | 17,275 / 35,178 / — | 17,259 / 35,181 / — |
| Sustained minimal, depth 8 | 105.71 / 107.07 / 116.25 | 38.10 / 66.83 / 95.27 | 62.97 / 117.03 / 121.03 | 65.74 / 68.18 / 118.41 |
| Idle gap 1 ms, depth 1 | 103.92 / 109.50 / 122.09 | 10.26 / 64.67 / 174.89 | 62.07 / 69.52 / 175.92 | 63.87 / 69.57 / 188.61 |
| Contended status, depth 1 | 117.39 / 121.35 / 133.31 | 17.53 / 21.56 / 62.46 | 75.18 / 79.09 / 106.18 | 77.60 / 82.08 / 94.27 |

At depth 1, predictive's about 2 us median edge over the 10 us control is consistent with requesting 8 us instead of 10 us under an approximately constant 52 us wake-up overshoot. It has the same poll count and nearly identical thread CPU to the control; it is not evidence that its learned state predicted completion. At depth 8 and sustained depth 8, predictive has a similar median to the control but worse p95, with no meaningful CPU reduction. Arithmetic and memory execution/queue effects are larger than the polling-policy median differences. Adaptive minimizes p50 in the minimal cases by polling rapidly, at substantially higher thread CPU and poll counts; its tails still reflect scheduling and workload variation.

## Evidence classification

| Contributor | Classification | Evidence and limits |
|---|---|---|
| Predictor decision quality | Contributing | 99.15% of depth-1 decisions choose the same 8 us fallback. It mostly acts as a fixed-delay controller. This explains its similarity to the 10 us control; it does not show every workload would benefit from a different decision. |
| Scheduler wake-up overshoot | Confirmed | Standalone host-only sleeps reproduce a roughly 52 us median overshoot for every requested duration, including 8 us, with or without GPU activity. Exact timer versus scheduler responsibility remains unresolved. |
| Observation feedback bias | Confirmed | Hits end the wait while misses drive further choices. The successful d1 observations update a late elapsed bucket after which no next decision is made; observed intervals are about 60 us wide. |
| Insufficient predictor history | Contributing | There are many observations and counter transitions, so raw sample count is not the problem. The history has low timing information: no exact completion labels, most decisions follow misses, and per-wait elapsed time omits queued command age. |
| Queue-depth effects | Confirmed | At depth 8, 78.2% of first observations already see completion and median submit-to-wait age is 62.68 us. The same elapsed-since-wait bucket therefore represents different command progress at different depths. |
| Runtime mutex contention | Confirmed | `wait()` holds the mutex through sleep. Contender `status()` latency is about 62–64 us for predictive/control, about 104 us fixed and under 1 us adaptive median. Separate competing submissions were not tested. |
| GPU execution variability | Contributing | GPU clocks ranged from idle 210 MHz to 1,950 MHz during active samples; active GPU telemetry reached 100% utilization. Host/device timestamps are not correlated, so its contribution to individual tiny-command latency is not measured directly. |

## Attribution summary

The largest established cause of the predictive-versus-adaptive p50 gap for minimal depth-1 work is the observation mechanism: the predictor selects an 8 us sleep, but `sleep_for` normally resumes about 52 us later than requested. Adaptive polling pays more host CPU to keep observing during that window and often returns around 8 us. This is supported by the standalone host sleep probe and matching runtime traces, rather than inferred from predictor labels.

The predictor adds a second limitation: because the only commonly selected decision is the 8 us fallback, predictive versus disabled is largely a fixed 8 us versus fixed 10 us comparison. The 2 us median difference tracks those request values and does not reduce polls or CPU. History is both feedback-censored and misaligned with queued command age. GPU clock and scheduling variation remain important for tails, but cannot explain the host-only sleep floor. No device-only speedup or exact GPU completion time is claimed.

The predictor has a plausible diagnostic use as a compact way to expose timing buckets, but PASS 12 finds no established performance advantage. Retain the diagnostic controller for reproducibility and suspend further predictor development. A future restart should require a separately justified observation mechanism or a measurement that establishes available host-side information can overcome queue-age and interval-censoring limits; do not increase predictor complexity based on these results.
