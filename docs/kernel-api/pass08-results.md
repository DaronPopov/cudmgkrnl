# Kernel API PASS 08 results

## Outcome

PASS 08 adds a public-API benchmark for ordinary CUDA launches and the existing resident dispatcher. No production execution, queue, protocol, lifecycle, ownership, recovery, or built-in operation code changed. The benchmark covers five developer-authored Independent bodies, seven geometries, three submission depths and three cooperative CTA counts. The supported conclusions are specific to this Release build and the RTX 3070 described below.

Starting revision: `390e95ddda57e8380d1814863dff93ac7b13c957`.

## Measurement boundaries

- **Host admission:** `steady_clock` immediately before and after public `Runtime::submit()`. It includes binding construction performed by the call, Runtime validation/admission, and ordinary launch enqueue or resident command publication.
- **Completion latency:** a start timestamp for each handle through that handle's `Runtime::wait()` return. Batched waits are performed in order, so later samples include time spent waiting for earlier handles in that batch.
- **Throughput:** confirmed submissions divided by elapsed wall time for each repeated submission/wait interval. It is not derived from latency samples.
- **Epoch lifecycle:** separate host intervals around `begin_epoch()` and `drain_epoch()`. Each geometry has one activation and one drain observation in this pass; those lifecycle observations are descriptive and not a repeated distribution.
- **Device execution:** unavailable per resident command. The persistent kernel spans commands, and its CUDA-event/profile duration includes idle polling and multiple commands. No device-only command time or achieved bandwidth is claimed.

The fixed workloads use geometry sizes 1, 127, 128, 129, 4,096, 65,537, and 1,048,576. They cover minimal work, 32 dependent arithmetic rounds, one float read plus one float write, five bindings, and eight bindings. Inputs and ten output buffers per Runtime are prepared before execution. CPU oracles run after timed intervals; resident outputs are downloaded after epoch drain. Each measured configuration used 5 warmups, 5 repetitions, and 30 submissions per repetition. Depth was 1, 8, or 64; CTA count was 1, 2, or 4. Five throughput repetition samples and 150 admission and completion observations are stored for each body/geometry/regime. p95 is omitted for the five-sample throughput and one-sample lifecycle records.

## Environment

| Item | Observed configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3070, compute capability 8.6, 46 SMs |
| Driver / CUDA | NVIDIA driver 615.71.09; CUDA Toolkit, NVCC and Runtime 13.4.92 |
| Host toolchain | GNU C++ 15.2.0; CMake 4.2.3; Ninja; Linux x86_64 |
| Build | Clean Release, `sm_86`, Runtime queue capacity 1,024 |
| GPU clocks | Not locked. Idle observation after collection: graphics/SM 210 MHz, memory 405 MHz; 46 C, 1% GPU utilization |
| Power | 220 W configured limit; no privileged clock or power changes |
| Other GPU clients | `nvidia-smi` showed no compute processes before and after the measured matrix; desktop display processes remained active |

The five machine-readable runs are `performance/release-depth{1,8,64}-cta1.json` and `performance/release-depth8-cta{2,4}.json`. They include raw aggregate statistics for all metrics, the per-geometry seeded regime order, correctness status, and environment metadata. Seed: `20261108`.

## Results

Ratios below use resident divided by ordinary for the same named metric. A throughput ratio above 1 would favor resident throughput; a completion-latency ratio below 1 would favor resident latency.

| Depth / CTA configuration | Median admission ratio | Median completion-latency ratio | Median throughput ratio |
|---|---:|---:|---:|
| 1 / 1 | 0.17 | 20.07 | 0.052 |
| 8 / 1 | 0.12 | 9.23 | 0.155 |
| 64 / 1 | 0.12 | 6.40 | 0.173 |
| 8 / 2 | 0.12 | 8.97 | 0.149 |
| 8 / 4 | 0.12 | 9.04 | 0.155 |

Admission medians favor resident execution because publication returns sooner than an ordinary CUDA launch enqueue. That advantage did not translate into faster host-observed completion or higher confirmed throughput for any measured geometry/body combination. Across all measured configurations, the resident/ordinary completion-latency ratio remained above 1 (minimum observed median ratio 4.87); the maximum was 219.74 for the most unfavorable pairing. Throughput ratios remained below 1.

At depth 8 and one CTA, median admission time across geometries increased from 1.372 microseconds for two bindings, to 1.414 microseconds for five, and 1.450 microseconds for eight in ordinary mode. Resident values were 0.162, 0.170, and 0.185 microseconds. The eight-binding pack therefore added a small, measurable host cost; the fixed resident command remains 160 bytes and its payload limit remains 128 bytes.

Increasing depth improved throughput for both regimes. For the minimal one-element case, ordinary throughput medians were 191,877, 452,536, and 542,035 submissions/s at depths 1, 8, and 64. Resident medians were 9,999, 70,787, and 95,178 submissions/s. The resident throughput ratio improved with batching but did not reach parity. At depth 64, the 1,024-entry configured capacity was respected.

Arithmetic intensity softened the comparison without reversing it. At depth 8 / one CTA, the median completion-latency ratio across geometries was 9.09 for minimal compute and 8.25 for 32-round arithmetic; corresponding throughput ratios were 0.156 and 0.147. This is evidence for the tested 32-round body only. Other arithmetic-round counts are supported by `--arithmetic-rounds` but were not included in this saved matrix.

CTA sensitivity was negligible for tiny commands and substantial for large geometries. For one million elements, moving from one CTA to two reduced resident completion latency by about 49–51% across the five bodies; four CTAs reduced it by about 75%. For one element, the same CTA changes were within roughly 0.5% of the one-CTA median. Four CTAs were the fastest tested configuration for the largest geometries, but resident latency remained above ordinary latency. CTA counts beyond four and their occupancy/resource limits were not tested.

The one-observation-per-geometry epoch measurements at depth 8 / one CTA ranged from 622 to 846 microseconds for activation (median 692 microseconds), and 270 to 493 microseconds for drain (median 352 microseconds). Thus lifecycle cost is material for short-lived workloads. The stored steady-state throughput excludes these intervals; include activation and drain when modeling one-shot resident work. The current run did not collect repeated lifecycle samples or a lifecycle-inclusive timing series for every configuration.

For an explicit epoch-inclusive comparison, summing `30 / median_throughput` across the five body runs at depth 8 / one CTA gives an estimated resident steady interval of 10.76 ms for 750 one-element submissions, versus 1.69 ms ordinary. Adding the recorded 846 microsecond activation and 352 microsecond drain gives about 11.96 ms for the resident epoch. For 750 one-million-element submissions, the corresponding steady interval estimates are 4.03 s resident and 31.3 ms ordinary; adding the same geometry's one-sample lifecycle intervals gives the resident total. These are derived from per-body median throughput plus separately measured single lifecycle observations, not one directly timed batch.

Median coefficient of variation across the five independent throughput repetitions was 0.6% for ordinary and 2.7% for resident at depth 8 / one CTA. These are repetition-level variations for this host/device state; they do not qualify clock-locked or cross-device behavior. Latency samples have 150 observations per result, so the recorded nearest-rank p95 is descriptive.

## Profiling and device timing

Nsight Systems 2026.3.2 collected a short CUDA API and kernel trace for minimal work at seven geometries. It observed 77 ordinary Independent kernel launches and seven cooperative persistent-kernel launches (one per resident epoch/geometry). CUDA API summary reported 77 `cudaLaunchKernel` and 7 `cudaLaunchCooperativeKernel` calls. The seven persistent-kernel GPU intervals had a 1.26 ms median and a 52.34 ms maximum because each interval spans the resident epoch and its commands; these values are not command execution times.

A same-command, low-sample comparison with profiling enabled versus disabled showed roughly 2.1x host admission time for both regimes; ordinary completion time was 1.28x and resident completion time 1.01x. The sample used only ten submissions per regime and is a perturbation check, not a correction factor. Nsight CPU context-switch tracing was disabled by system configuration. Nsight Compute was not found. GPU kernel-level conclusions remain unqualified.

## Answers and engineering interpretation

1. **Sizes where resident reduced completion latency:** none among 1 through 1,048,576 elements in these bodies/configurations.
2. **Where ordinary performed better:** ordinary had lower host-observed completion latency and higher confirmed throughput throughout the measured matrix.
3. **Arithmetic intensity:** 32 dependent rounds narrowed the median latency penalty versus minimal compute, though throughput remained slower. More arithmetic regimes remain unqualified.
4. **Submission depth:** larger bounded batches improved throughput in both modes and improved resident/ordinary throughput ratio from 0.052 at depth 1 to 0.173 at depth 64.
5. **Buffer count:** admission cost rose modestly from two to eight bindings in both regimes. No evidence showed payload length changing device execution time.
6. **CTA count:** more CTAs substantially helped the largest resident work sizes and did almost nothing for tiny work. Four was the best tested large-work count; it did not make resident faster overall.
7. **Epoch overhead:** activation and drain are each hundreds of microseconds here and dominate short-lived command groups unless amortized across work.
8. **Evidence:** clean Release benchmark JSON contains five repetitions, 150 per-submission admission/completion observations per configuration, CPU oracle success, and the environment. Debug/Release regression and sanitizer outcomes are below.
9. **Unqualified comparisons:** per-command device time, achieved device bandwidth, locked-clock behavior, repeated lifecycle distributions, CTA counts above four, arithmetic-round sweeps, other GPUs/toolchains, and exclusive control of the display GPU.
10. **Next bottleneck to investigate:** resident completion observation uses the Runtime's default 50 microsecond sleep between polls. The resident API also pays cooperative grid synchronization and a permanently resident kernel lifecycle. A focused future pass should first separate poll delay from device command/service delay using test-only instrumentation or an adaptive-wait experiment; this pass makes no production change.

## Regression and gates

- Clean Debug build: succeeded. Configured CTest: 31/31 passed, 0 skipped or failed.
- Clean Release build: succeeded. Configured CTest: 31/31 passed, 0 skipped or failed.
- The configured suites included existing API, fault/recovery, extended stress, external consumer, Memcheck, Racecheck, and Synccheck checks. SumFloat and existing built-in paths passed their regression tests.
- Focused benchmark Compute Sanitizer checks: Memcheck 0 errors; Racecheck 0 hazards, errors, or warnings; Synccheck 0 errors.
- External consumer qualification: included and passed in both configured suites.
- Device-only timing: unavailable. Nsight Systems trace: collected, with limits above. No Nsight Compute run.

| Gate | Status |
|---|---|
| A — benchmark infrastructure | Qualified |
| B — controlled comparison | Qualified for the measured RTX 3070 Release matrix; lifecycle distributions and other devices remain unqualified |
| C — regression | Qualified on the current host/device/toolchain |
| D — device timing and profiling | Device-only timing unavailable; Nsight Systems trace collected; Nsight Compute unavailable |

## Revision and publication

The final commit SHA is included in the PASS 08 completion message. The branch is `main`, tracking
`origin/main`; only this pass's CMake, benchmark and Kernel API documentation/result files are
included. Pre-existing deletions under `docs/mapping/` and `docs/testing/` remain untouched.
