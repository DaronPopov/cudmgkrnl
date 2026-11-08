# PASS 08 measurement methodology

## Boundaries

| Measurement | Start and end | Included work |
|---|---|---|
| Host admission | Immediately before `Runtime::submit()` through return | Public argument collection, Runtime validation and admission, then ordinary launch enqueue or resident ring publication |
| Completion latency | Per submission: timestamp immediately before submit through the corresponding `Runtime::wait(handle)` return | Admission, queueing, device work, Runtime completion observation, and any earlier handles waited in the same batch |
| Sustained throughput | Repetition start through all batch waits returning | Confirmed completions divided by wall time; includes host submission and observation |
| Epoch activation/drain | Host call start through `begin_epoch()` / `drain_epoch()` return | Resident launch/start acknowledgement or stop, exit confirmation, stream synchronization and retirement |

With depth greater than one, each latency is individually timestamped at its own wait return. The wait loop is ordered, so later waits can include host delay from waiting earlier handles. Throughput is a repetition level statistic, not a sum of individual latencies. The dispatcher remains alive across resident commands; CUDA events around it would time the persistent kernel lifetime, not an individual command. Device-only command timing is therefore unavailable.

## Workloads and controls

The executable uses the same five developer authored Independent bodies through ordinary and active-epoch submission. Inputs and Runtime-owned allocations are initialized before timing. Correctness downloads and CPU comparisons occur outside measured sections. Warmup submissions precede each case. Independent repetitions are summarized with sample count, median, mean, min, max, population standard deviation and nearest-rank p95. Tiny p95 values are descriptive only.

Geometry is fixed at 1, 127, 128, 129, 4,096, 65,537 and 1,048,576. The irregular points expose behavior around 128-thread mapping boundaries. Queue capacity is 1,024; configured depth must not exceed it. CTA and depth sweeps are separate executable invocations. Regime order is seeded and shuffled per geometry when both paths run.

The output includes GPU name, compute capability, SM count, CUDA driver API version, CUDA Runtime version, host compiler version, CMake build configuration, and random seed. Capture `nvidia-smi -q`, NVCC and CMake versions alongside each qualification run for physical driver, clock, power and system-load context. Clocks are not locked. Do not run unrelated CUDA workloads during collection; desktop display processes may remain active.

## Interpretation limits

Host admission is not device execution time. Host completion latency is not kernel duration. The memory body transfers 8 bytes per logical element (one 4-byte read plus one 4-byte write), but no achieved bandwidth claim follows without device elapsed time. Epoch-inclusive short-lived cost is command-path cost plus separately measured activation and drain; report the lifecycle samples as well as steady-state command measurements. Nsight profiling is not included in the benchmark interval and has not been used for the representative records unless explicitly noted in the result report.
