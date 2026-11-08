# PASS 10 SumFloat performance methodology

`cudmgkrnl_reduction_benchmark` compares ordinary and resident SumFloat in a Release-capable public-API harness. By default it covers 256, 4,096, 65,536, and 1,048,576 elements; resident CTA candidates 1/2/4/8/16/32/46/64; five warm-ups; and 25 measured submissions per case. Options are `--mode both|ordinary|resident`, `--wait-policy fixed|adaptive`, `--warmup N`, `--samples N`, and `--output PATH`.

For each sample, `admission_us` brackets only the synchronous `Runtime::submit()` call. `host_completion_us` brackets submit through public `Runtime::wait()` returning. It includes launch/dispatch, command work, host scheduling, and the Runtime's completion-observation policy. `effective_bandwidth_gbps` is input bytes divided by this host-observed interval; it is not device DRAM bandwidth. `device_elapsed_us` is intentionally blank because Runtime does not expose its owned stream for valid CUDA event timing. Allocation, input upload, and final output validation are outside sample boundaries.

Ordinary `wait()` synchronizes the Runtime stream. Resident `wait()` observes the completed ticket with the selected host wait policy; fixed sleep remains the default. This makes the end-to-end public latency comparison useful but does not isolate GPU kernel time. Submission latency and host completion latency remain separate CSV fields. No Runtime default or device synchronization policy changes for benchmarking.

Use `--wait-policy adaptive` only as a separately labeled host-observation experiment; ordinary stream synchronization does not use that polling loop. The CSV includes each sample, mode, count, CTA count, wait policy, input bytes, derived effective bandwidth, GPU, and CUDA version. Check `nvidia-smi` before and after a run. Contended runs remain descriptive local observations, not a speedup claim.

## Collected Release baseline

The full matrix ran with 5 warm-ups and 25 samples per case on the RTX 3070, CUDA 13.4, fixed wait policy. Every resident CTA candidate was accepted by the Runtime. Values below are host completion median / nearest-rank p95 in microseconds; the full 900-row sample set is in `pass10-performance-samples.csv`.

| Elements | Ordinary (CTA field 1) | Resident 1 CTA | Resident 8 CTAs | Resident 32 CTAs | Resident 64 CTAs |
|---:|---:|---:|---:|---:|---:|
| 256 | 5.904 / 6.532 | 102.818 / 103.663 | 103.203 / 114.747 | 102.898 / 106.066 | 102.982 / 103.811 |
| 4,096 | 11.212 / 17.402 | 102.758 / 103.814 | 102.724 / 103.321 | 102.951 / 103.367 | 102.700 / 103.355 |
| 65,536 | 95.759 / 96.349 | 102.749 / 205.177 | 102.847 / 106.169 | 102.869 / 103.992 | 102.898 / 109.266 |
| 1,048,576 | 1,363.211 / 2,877.880 | 1,407.108 / 2,675.225 | 205.110 / 282.515 | 102.944 / 206.076 | 102.789 / 165.916 |

Admission medians ranged around 1.4–1.9 microseconds for ordinary submits and 0.2–0.3 microseconds for resident publications; every raw admission sample is preserved in the CSV. At resident 1–4 CTAs for 1,048,576 elements, the median host completion was 1,407 / 716 / 409 microseconds; 16/46 CTAs measured 205 / 103 microseconds.

This is a limited host-latency characterization. Device-only elapsed time was unavailable by design. The resident fixed 50-microsecond polling delay plus host scheduling creates a roughly 100-microsecond floor for small operations, while ordinary wait synchronizes its stream. `nvidia-smi` showed utilization varying from 10% before the first sweep to 85% immediately after, then 12% after the repeat sweep; Zed and Chrome GPU processes were present throughout. The repeat's representative medians were similar, but p95/max outliers reached multiple milliseconds. These measurements do not establish a kernel-only speedup or a stable performance ranking.
