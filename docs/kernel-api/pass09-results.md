# Kernel API PASS 09 results

## Revision and scope

- Starting and final inspected revision before this pass: `888b5d82f0a02853d0b681b8f2064c6e314028e7`.
- Branch: `main`, tracking `origin/main`; the branch was clean relative to its remote before this pass.
- Production dispatcher scheduling, command ABI/protocol, lifecycle, ownership, and public API behavior were not changed. All dispatcher timestamp code and the diagnostic host hooks compile only under the opt-in `CUDMGKRNL_BUILD_DIAGNOSTICS` target.
- Hardware: NVIDIA GeForce RTX 3070, compute capability 8.6, 46 SMs, 220 W power limit. CUDA driver/runtime 13.4.0 (driver API 13040), NVCC 13.4.92, GCC 15.2.0, CMake 4.2.3, Release and Debug, CUDA architecture 86. GPU clocks were not locked; a later idle observation was 210 MHz graphics/SM and 405 MHz memory, 46 C, 1% utilization. A separate `nvidia-smi` observation reported 1,935 MHz graphics / 6,801 MHz memory and 38% utilization. This variability is a material limitation; no privileged clock control was used.

## Implementation and source boundaries

The deliverables are under `benchmarks/kernel_api/diagnostics/` and `docs/kernel-api/diagnostics/`. The public-API harness supports four Independent bodies, timing configuration and JSON output; `sync_probe` times isolated CTA/grid synchronization loops. The diagnostic target stores at most 1,024 ticket/epoch-qualified records within the mapped epoch ring. A 1,100-command test exercised ring reuse; snapshot returned exactly the newest 1,024 tickets (77–1100), with no stale or duplicate ticket.

The source-grounded timeline and actual synchronization primitive inventory are in [boundary inventory](diagnostics/boundary-inventory.md). Host H0-to-H1 submit duration is measured, but H2 publication is inside `submit()` and not separately observable. Device command selection and internal dispatcher stages use same-lane timestamps; there is no separate device acknowledgement. Host-to-device publication/observation delay is unresolved because clocks are not correlated. Host H3 observation and H4 retirement occur together in the locked runtime observation path and are not separable through public APIs.

## Results

Paired uninstrumented and instrumented Release measurements are checked in under [`diagnostics/results/`](diagnostics/results/). Each attribution run used 5 warmups, 5 repetitions, 30 commands per repetition, and correctness verification outside the timed loop. The paired instrumented matrix used fixed wait; additional resident wait-policy and CTA-count sweeps were diagnostic-off. Host metrics have 150 admission/latency observations and five throughput observations. See [methodology](diagnostics/timing-methodology.md) for clock domains, quantization, the schema, and limitations.

| Workload / geometry / depth / CTAs | Host admission median | Host completion median (diagnostics off) | Confirmed throughput median (off) | Instrumentation on vs off completion / throughput |
|---|---:|---:|---:|---:|
| Minimal / 1 / 1 / 1 | 0.243 us | 102.577 us | 10,000/s | +0.03% / ~0% |
| Minimal / 1 / 8 / 1 | 0.160 us | 103.468 us | 71,899/s | -0.08% / +0.18% |
| Arithmetic, 32 rounds / 4,096 / 8 / 1 | 0.169 us | 104.631 us | 33,491/s | -0.04% / -0.55% |
| Memory / 1,048,576 / 8 / 1 | 0.167 us | 17.590 ms | 231/s | -1.62% / +0.22% |
| Multi8 / 4,096 / 64 / 4 | 0.196 us | 211.812 us | 71,006/s | +47.4% / -19.8% |

These diagnostics-off records use the PASS09 harness. PASS08 provides a separate uninstrumented comparison: tiny depth-1 minimal ordinary completion median was 5.145 us and 190,667 submissions/s, versus resident 102.604 us and 9,998/s. At depth 8, ordinary was 11.501 us / 447,882/s and resident was 103.467 us / 70,787/s for the corresponding tiny case. Resident host admission is faster (about 0.16–0.24 us here, versus approximately 1.3–1.5 us in PASS08 ordinary); that does not offset completion-observation costs. PASS08 numbers are linked in [PASS08 results](pass08-results.md).

Additional diagnostic-off runs varied resident CTA counts at tiny depth 8: throughput medians were 71,899/s (1 CTA), 64,667/s (2 CTAs), and 71,987/s (4 CTAs), with completion medians all near 103–104 us. This small-run sample does not show a robust CTA-count trend. The existing adaptive wait policy at tiny depth 1 reduced completion median from fixed 102.577 us to 7.783 us and increased throughput from 10,000/s to 127,850/s; it made 57.3 polls/command and observed 0.71 us sleep/command. At depth 8 adaptive throughput was 86,666/s versus fixed 71,899/s, but completion and throughput variation were high (adaptive latency standard deviation 25.55 us and throughput standard deviation 14,801/s). These results make wait cadence the clearest candidate while limiting the conclusion to these cases.

The runtime counters showed 1.02 polls/command and 101.3 us of observed sleep/command at tiny depth 1, compared with 0.14 polls and 13.8 us at depth 8. For the large memory workload there were 43.3 polls and 4.318 ms of observed host sleep per command. The configured fixed sleep request is 50 us; observed sleep includes OS scheduling granularity. These are host-side aggregate counters, not device execution intervals.

Enabled device timestamp records commonly reported 1.024–2.048 us dispatch/decode/store stage deltas. Device-local representative medians (instrumented) were 6.144 us total for minimal n=1, 21.504 us for arithmetic n=4096, 4.293 ms for memory n=1,048,576, and 10.240 us for multi8 n=4096. CTA0 lane work is not whole-grid completion; the tail interval includes work by other CTAs plus the production barrier. Same-lane `%globaltimer` read calibration yielded 99,693/100,000 zero deltas and a 1,024 ns minimum nonzero delta. Treat all small stage values as coarse, quantized buckets. The enabled-run regression in multi8 (47.4% latency, 19.8% throughput) demonstrates material instrumentation perturbation in that configuration; arithmetic and memory did not show a significant shift in this paired run. Earlier exploratory arithmetic runs varied more, reinforcing the need to retain repetition variance and avoid generalizing across workloads.

The separate 1,000-barrier probe measured median CTA-local synchronization at 18.432 us (18.432 ns/barrier) for 1, 2, and 4 CTAs, and cooperative grid synchronization at 686.080 us (686.080 ns/barrier) at 1 CTA, 687.104 us (687.104 ns/barrier) at 2, and 695.296 us (695.296 ns/barrier) at 4 CTAs. This synthetic test is not a command-level decomposition. It supports the interpretation that cooperative barriers are a meaningful cost, but not that they alone dominate the full observed gap. See [`synchronization-probe.json`](diagnostics/results/synchronization-probe.json).

Epoch activation and drain were recorded separately in every diagnostic JSON file; each is one sample per run (representative activation around 0.8–0.9 ms and drain around 0.3–0.4 ms). Short-lived resident use must account for both. Stable distributions require more independent lifecycle repetitions.

## Profiling and device timing qualification

A focused Nsight Systems trace (`nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none`) recorded the resident benchmark. The GPU kernel summary shows one persistent dispatcher launch, 1.450 ms in the captured run, and the CUDA API summary shows one cooperative launch plus 29 stream synchronizations. It confirms launch frequency and persistent lifetime only; it cannot attribute work to individual commands. Profiling-run throughput was 63,523/s versus an adjacent unprofiled run near 72,000/s (about 12% lower), while median completion was 107.1 us versus about 103.5 us. This small-run comparison is a rough profiler-overhead indication, not a controlled overhead estimate. The `.nsys-rep` was kept in `/tmp` and is not committed. Nsight Compute was unavailable.

`%globaltimer` was validated for same-lane, same-device subtraction on the qualified target only; no cross-SM subtraction occurs. NVIDIA documents `%globaltimer` as target-specific and `clock64()` as an SM counter. The observed effective resolution of about 1.024 us limits small-interval claims. No valid per-command device-only comparison between ordinary and resident execution was established. CUDA events around the persistent kernel would measure its multi-command lifetime and are not used as per-command timing.

Conventional profiling cannot assign a persistent kernel's lifetime to individual commands without intrusive tracing.

## Attribution and gates

- **Gate A — qualified.** Source timeline, observable boundaries, opt-in bounded instrumentation, same-lane timer basis, correctness, multi-CTA and 1,100-command ring-reuse tests, plus disabled instrumentation test are present. Timer precision is explicitly limited.
- **Gate B — partially qualified, not complete attribution.** Representative cases, host polling and primitive synchronization probes, and instrumentation perturbation were measured. Full ordinary/resident gap attribution remains unresolved because publication observation lacks clock correlation, H3/H4 are inseparable, device timer is coarse, and diagnostic perturbation is material.
- **Gate C — qualified.** Clean diagnostic-enabled Debug and Release builds each passed 39/39 configured CTest targets, including external consumer checks and diagnostic Memcheck, Racecheck, and Synccheck. After the final benchmark-output metadata change, the 8 diagnostic and synchronization CTests passed again in both configurations.
- **Gate D — qualified for a future experiment, not implementation.** Fixed completion wait is the highest-confidence bottleneck for tiny single-outstanding work; the existing adaptive mode reduced median completion by about 92% in the direct case, though it had variable depth-8 results and higher polling activity. The focused candidate is broader evaluation of wait policy/defaults. Preserve system-scope acquire/release, stream order, timeout and recovery fences, and retirement. Validate with fixed/adaptive depth 1/8, body-size sweeps, sustained stress, recovery, and CPU contention; roll back a default change if correctness changes or results regress beyond run-to-run variation.

The report distinguishes direct measurements from interpretation in [bottleneck analysis](diagnostics/bottleneck-analysis.md). No inference of achieved device bandwidth is made, and no workload claims resident execution is faster.
