# PASS 11 — Predictive Observation Controller

## Scope and starting state

PASS 11 started at `6cb222c77de22582420b7459dcead6b28cea1837`, on `main` equal to `origin/main`. The worktree already had unstaged deletions under `docs/mapping/` and `docs/testing/`; they remain untouched and are excluded from this pass.

The implementation changes only host completion-observation scheduling. It does not modify `src/cuda/persistent_dispatcher.cu`, ring fields, command ABI, public runtime behavior/defaults, or cooperative barriers. The single resident completion authority remains `Runtime::Impl::observe_persistent()`: system-scope acquire-load `completed`, match each record's generation/epoch/ticket, set `Completed`, and release retained buffer references. A prediction never performs any of those actions.

## Private policy seam

`Runtime::wait()` still calls `observe_persistent()` before deciding whether to continue. For a resident record that remains `Executing`, it checks the same stream-query error path and 30-second deadline, then asks the private `ObservationController` for the next delay. A delay of zero causes another normal observation loop iteration. Nonzero delays use the existing `sleep_for` path and existing requested/observed sleep counters. Query failure, timeout, epoch failure, drain, recovery and retirement logic remain in their original paths.

The production-facing `RuntimeConfig::WaitPolicy` remains Fixed or Adaptive. Its default is still fixed 50 us. When configured for Adaptive, the original 64 immediate poll opportunities and subsequent 1, 2, 4, …, 50 us sleep sequence are preserved. The diagnostic build provides a private hook for the four experiment policies. The disabled control requests a deterministic 10 us delay after each miss; all four arms call the same completion authority and benchmark bookkeeping.

The diagnostic build counts lock contention with a relaxed global atomic and uses `try_lock` in the existing lock helper used by submit, wait, status and related runtime operations. The normal production build retains the regular mutex lock path. The benchmark's optional contending thread invokes `status()` for the waited handle and records its call latency and lock-contention count. `status()` can itself observe/retire only through the same `observe_persistent()` authority.

## Predictor state and rules

The controller stores four `uint8_t` values (four bytes total); each value is constrained to the two-bit range 0–3. They form a fixed table indexed only by elapsed host time since entry to `wait()`:

| Elapsed bucket | Range |
|---|---:|
| 0 | 0–2 us |
| 1 | 2–8 us |
| 2 | 8–32 us |
| 3 | 32 us and later |

The counters start deterministically at **Weakly not ready (1)**. No workload-class field is used: elapsed-time buckets always map to one of four valid entries, so there is no unbounded or unknown-workload allocation path. `begin_epoch()` resets predictor state; the diagnostic benchmark resets it after warmup so each measured run starts cold.

For the bucket associated with an authoritative observation, a hit (requested ticket covered by the acquired completion watermark) increments the counter up to 3. A miss decrements it down to 0. The table state selects the following bounded delay:

| Counter | State | Delay |
|---:|---|---:|
| 0 | Strongly not ready | 8 us fallback |
| 1 | Weakly not ready | 4 us cold start |
| 2 | Weakly ready | 1 us |
| 3 | Strongly ready | immediate observation |

The maximum requested delay is 8 us. State and statistics use fixed storage; no extra lock, device field, command field, or dynamic history is added. The public completion wait timeout stays 30 seconds.

An early observation is simply a miss: it updates the counter and schedules a bounded next check. A hit says completion was visible at that host observation; it does not identify when the GPU completed. Policy-selected polling creates censored, feedback-biased samples: rapid polling yields more misses and tightly spaced hits, while sleep policies observe only a completion interval. No exact completion-time label, host/device clock correlation, or “late penalty” is inferred. The measured gap between requested and observed sleeps is reported as OS wake-up overshoot, not GPU completion lateness.

The controller's isolated CPU microbenchmark reports cost per lookup/update pair separately from runtime metrics. It does not insert timer reads around each production poll. Diagnostic observation counters and try-lock accounting are compiled only into the opt-in diagnostic runtime.

## Correctness and ownership qualification

The explicit proof boundary is unchanged:

```text
Prediction -> delay recommendation only
Acquire-observed completed watermark -> record completion and resource retirement
Confirmed dispatcher exit + stream synchronization + settled queue -> ring release
```

The deterministic unit test exercises cold state, counter saturation in both directions, miss/hit updates, fallback, bounds, reset, and fixed/adaptive/disabled schedules. A dedicated predictive ring-reuse CTest exercises 1,100 commands with depth 64. The resident fault suite selects the predictive policy and runs successful completion, held-worker timeout, drain timeout, query failure, failed recovery synchronization, retained-resource checks, later successful recovery and output verification. Existing generation/epoch, multiple-command ordering, concurrent runtime-interleaving and buffer retirement suites remain enabled.

The diagnostic build extends CTest to exercise the predictive benchmark under Memcheck, Racecheck and Synccheck. These device tools qualify the unchanged CUDA path used by predictive host waiting; the predictor itself has no device-visible state.

## Benchmark design

The public-API diagnostic benchmark accepts `--wait fixed|adaptive|predictive|disabled`. The `disabled` policy is a deterministic 10 us schedule through the same seam. It isolates predictor lookup/update effects from the common benchmark/observation counters and supplies an intermediate sleep cadence; it is not a zero-wait or production baseline. Existing fixed and adaptive policies remain separate controls.

All policy arms use identical inputs, body, geometry, queue depth, CTA count, verification, warmup count and repetitions within a cell. Predictor history is reset after warmup. Device timestamp diagnostics are off for policy timings. Linux `CLOCK_THREAD_CPUTIME_ID` records CPU time in the benchmark's waiting thread; unsupported platforms emit unavailable values. Optional contention runs create a competing host thread that calls `status()` and report its latency and measured mutex contention.

`benchmarks/kernel_api/diagnostics/run_pass11_matrix.py` reproduces the 40-run matrix. Raw JSON is under [`diagnostics/results/pass11/`](diagnostics/results/pass11/); each result includes host latency and throughput summaries, per-repetition latency dispersion, poll/sleep totals, thread CPU time, observation hit/miss counts, predictor table/fallback/update counts, optional status-call contention, correctness and environment configuration.

Latency p50/p95/p99 are computed over confirmed host wait-return samples. p99 is suppressed below 500 samples; thus the 100-sample memory, 90-sample idle-gap and 180-sample contention cells do not report p99. Throughput is confirmed completions per elapsed second per repetition. CPU time is thread CPU, not wall time or full-process utilization. Predictor misses/hits are poll outcomes, not failure classifications.

## Measurement limits

The benchmark ran on an RTX 3070 (sm_86), CUDA 13.4.92/toolkit and driver API 13.4. GPU clocks were not locked; sampled clocks ranged from roughly 210 to 525 MHz and observed utilization varied during the session. The desktop compositor, Zed and another graphics client remained active. Host scheduling jitter was material: for tiny depth-1 predictive work, requested sleep averaged 8.1 us but observed sleep averaged 59.5 us. This host-side overshoot is a direct likely cause of the latency gap; it does not establish any device execution-time change.

No new device timing was enabled. PASS 09's coarse `%globaltimer` resolution, diagnostic perturbation, lack of host/device clock correlation and inability to isolate per-command device execution remain in force. PASS 08 ordinary timings are contextual, not a same-build control for this policy experiment.
