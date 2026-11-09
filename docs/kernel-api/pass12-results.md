# Kernel API PASS 12 results

## Revision and scope

- Expected and verified starting revision: `f4d9df415109c25e7eff8cd2b838a02ce5e5a2c4`.
- Branch at start: `main`; `HEAD` and `origin/main` matched.
- Changes are diagnostic-only. The four-entry predictor algorithm and rules, production wait defaults, dispatcher, barriers, command ABI, public behavior, completion watermark, timeout and recovery logic remain unchanged.
- The pre-existing unstaged deletions under `docs/mapping/` and `docs/testing/` remain outside this work.

See the [failure attribution report](pass12-failure-attribution.md) for source trace, evidence, limitations and the full matrix. The PASS 12 implementation adds a bounded diagnostic wait trace, mutex timing counters, a standalone host sleep probe and a process-order-rotated matrix runner. Trace capacity is fixed at 8,192 records and the runtime emits no synchronous trace I/O in `wait()`.

## Main finding

The short-work performance gap is mostly the host observation mechanism. On this host an 8 us `sleep_for` usually resumes around 60 us later, including in a CUDA-free host probe. The predictor chooses its 8 us fallback in 99.15% of 1,532 trace-recorded decisions, so it behaves like a fixed 8 us delay. This makes predictive and disabled-control polling almost identical; the roughly 2 us median difference follows their 8 us versus 10 us requested delays, with the same poll count and CPU use.

Adaptive polling returns around 8 us median for minimal depth-1 work because it performs about 49 observations per command instead of sleeping through the host wake-up floor. Its thread CPU use is about 7.4 us/command versus about 2.1 us for predictive and disabled. This is a latency-versus-CPU tradeoff, not a device execution speedup.

The observed completion transition is interval-censored by host observations. Minimal depth-1 traces bracket visibility across about 60.3 us median; the trace does not report exact GPU completion time. At depth 8, 391/500 commands were already complete at the first observation, with median command age 62.7 us. The elapsed-wait bucket therefore confounds queue age with execution progress across queue depths.

## Qualification gates

| Gate | Result |
|---|---|
| A — Reconstruct failure | Complete. PASS 11 comparison was reproduced in three independently launched processes per policy with rotated policy order before trace changes. |
| B — Decision audit | Complete. Three 500-command depth-1 trace runs produced 4,532 observation rows and 1,532 decisions with no drops. Additional workload traces exposed class-dependent elapsed-bucket outcomes; the sustained trace reached its 8,192-row bound and dropped 51 later records, which is reported. |
| C — Timing decomposition | Complete within host clock limits. Submission-to-wait age, first observation, inter-observation interval, update/decision CPU time, requested/actual sleep, wake-to-observation and observation-to-return are recorded. Device timestamps were not added. |
| D — Wake-up isolation | Complete. Seven requested durations were measured in four host/GPU load conditions, with 200 samples per duration and three independent processes per condition. |
| E — Training feedback | Complete. Bucket hit/miss transitions, fallback decisions, counter saturation and depth-dependent command age are analyzed. No alternative predictor was trained. |
| F — Mutex attribution | Partially complete. Wait/status lock acquisition and hold totals plus competing status latency were measured. Competing submission latency was not isolated because adding another published command would alter queue/workload conditions. |
| G — Controlled matrix | Complete. 84 verified Release processes cover four policies and seven required workload/depth conditions, with three process repetitions and rotated policy order. |
| H — Correctness/noninterference | Complete for tested build paths. No dispatcher, barrier, ABI, public API behavior, production default, completion authority, or recovery rule changed. Trace is diagnostic-only and bounded. |

## Build and test qualification

- Debug build: passed.
- Release build: passed.
- Debug CTest: 41/41 passed.
- Release CTest: 41/41 passed.
- Configured Compute Sanitizer Memcheck, Racecheck and Synccheck tests passed in both CTest suites, including resident fault and diagnostic paths.
- Trace-enabled depth-1 and depth-8 benchmark runs completed with output verification; each recorded under 8,192 records with zero drops.
- Trace-disabled versus trace-enabled depth-1 runs retained the same roughly 1.02 observations/command. Across three processes, trace increased median latency from 61.17 to 61.38 us and thread CPU from 2.09 to 2.30 us/command; p95/p99 ranges overlapped.
- `git diff --check`: passed after code, harness and report changes.
- All 113 JSON result files parse, and all 9 JSONL trace sidecars match their declared captured-record counts; sustained traces report their bounded overflow explicitly.
- Final revision and remote verification are reported in the completion message.

## Performance interpretation

Three-process matrix medians show predictive and disabled-control p50s close across minimal depth 1/8, idle gap, sustained work and contended status. Predictive depth-8 p95/p99 are worse than the disabled arm in the tested minimal and sustained cases. For large memory work the four policies are within run variation relative to roughly 17.3 ms p50 and 35.2 ms p95. Adaptive improves p50 for minimal depth 1/8 but costs substantially more thread CPU and polls. No policy result establishes a GPU execution speedup.

The host-only sleep probe confirms a roughly 52 us median wake-up overshoot for requested sleeps from 1 through 50 us. The same median occurs during 100% GPU utilization and with a competing busy CPU thread, though p99 overshoot widens in some conditions. Sleeping-thread CPU was about 1.4–1.95 us per sleep. The exact division between timer granularity and scheduler dispatch remains unresolved.

## Failure classification

| Contributor | Classification |
|---|---|
| Predictor decision quality | Contributing |
| Scheduler wake-up overshoot | Confirmed |
| Observation feedback bias | Confirmed |
| Insufficient predictor history | Contributing; information quality, rather than raw sample count |
| Queue-depth effects | Confirmed |
| Runtime mutex contention | Confirmed under the measured contender workload |
| GPU execution variability | Contributing to variation; per-command share unresolved |

## Final questions and decision

1. **Is it learning meaningful execution information?** Mostly no for short depth-1 work: 99.15% of decisions choose the 8 us fallback. It accumulates late-bucket hits that usually cannot affect another decision before the wait returns.
2. **Is OS wake-up latency the dominant obstacle on this host?** Yes for minimal resident work. The independent host-only probe reproduces the runtime's approximately 60 us observed sleep from an 8 us request.
3. **Does current observation history contain enough information?** It has enough samples to saturate counters, but not enough timing information for precise prediction: outcomes are interval-censored and policy-selected, and command submission age is missing from the predictor input.
4. **Is the predictor limited by algorithm, inputs or mechanism?** Primarily by the host sleep/observation mechanism, then by input alignment and feedback censoring. The measured counter algorithm mostly reproduces a fixed delay; there is no evidence that adding complexity would solve the host wake floor.
5. **Is more predictor research justified?** Not yet. Keep the diagnostic predictor and suspend further development until a separate, evidence-backed observation mechanism or useful host-side signal is demonstrated.

**Recommendation:** retain the diagnostic predictor but suspend further development. Do not tune the counter or introduce a more complex predictor from this evidence.

## Reproduction

Build with `CUDMGKRNL_BUILD_DIAGNOSTICS=ON`, then run:

```sh
python3 benchmarks/kernel_api/diagnostics/run_pass12_matrix.py --process-repetitions 3
```

The default output is `docs/kernel-api/diagnostics/results/pass12/matrix/`. For isolated host sleep timing, run `build/pass11-release/cudmgkrnl_kernel_api_host_sleep_probe --samples 200 --repetitions 3 --competing off` or `--competing on`. To record predictor decisions, pass `--trace on` to `cudmgkrnl_kernel_api_attribution_benchmark`; it writes a bounded JSONL sidecar next to its summary output.
