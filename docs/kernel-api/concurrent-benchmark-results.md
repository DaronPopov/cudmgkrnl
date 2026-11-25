# Concurrent versus sequential dispatch benchmark

## Outcome

This implementation has no demonstrated throughput advantage in this matrix.
Tiny commands are slower, arithmetic is approximately tied, and memory commands
are slower with concurrent execution. Keep concurrent execution opt-in. These
results do not justify changing defaults or claiming a high-throughput improvement.

## Method

RTX 3070, Release production Runtime library (not the diagnostic/test library),
adaptive host waiting and the independent-admission guard enabled in both modes.
Three independent process runs per cell, each with three measured repetitions;
sequential/concurrent order rotates between processes. Warmup is 16 commands.
Queue depth is eight, with one shared read-only input and eight separate output
allocations. Each batch submits eight commands then waits on the last ticket,
whose completed prefix proves settlement of the whole batch. This avoids relying
on early completed record identities remaining reusable throughout admission.

Total resident CTA counts match: sequential 3 versus concurrent 2 execution CTAs
plus 1 scheduler, and sequential 9 versus concurrent 8 plus 1 scheduler. Each CTA
has 128 threads. Equal CTA count does not establish equal register footprint,
occupancy or useful execution capacity: resource use differs between kernels.
One CTA executes each concurrent command; the sequential grid distributes each
command across its execution CTAs.

Minimal: 1 element, 8,000 commands/repetition. Arithmetic: 4,096 elements,
128 dependent explicit fused multiply-add rounds, 512 commands/repetition.
Memory: 1,048,576 elements, one float read/write per element, 32 commands/repetition.
Final outputs for all eight buffers are checked against CPU expectations after
verified drain. The oracle does not independently inspect every overwritten
intermediate command result. No processes failed or skipped.

The desktop GPU remained active (Zed was the compute/graphics client at inventory),
clocks were not locked, and per-run GPU clocks/utilization and host load are saved
in the manifest. No concurrent builds or GPU test suites ran during measurement.
CUDA toolkit/runtime configuration is the existing CUDA 13.4/architecture-86 build;
raw driver version and binary checksum are in build-metadata.json.

## Results

Each entry is the median across the three process summaries. Throughput includes
submission, host observation and batch waits, excluding activation, warmup, drain,
transfers and verification. Batch latency is from the first submission starting to
the last-ticket wait returning; it is not per-command GPU execution time. CPU is
process CPU time divided by measured elapsed time, percent of one core. No device
timing is available. Small memory sample counts do not support stable tail claims;
p95/p99 in raw JSON are descriptive samples only.

| Workload | Total CTAs | Sequential commands/s | Concurrent commands/s | Concurrent change | Batch p50 µs sequential / concurrent | CPU % sequential / concurrent |
|---|---:|---:|---:|---:|---:|---:|
| minimal | 3 | 108,851 | 88,887 | -18.3% | 67.32 / 68.34 | 22.57 / 19.28 |
| minimal | 9 | 111,749 | 91,404 | -18.2% | 67.19 / 67.61 | 22.59 / 19.18 |
| arithmetic | 3 | 45,304 | 45,309 | +0.0% | 177.52 / 177.57 | 10.86 / 11.05 |
| arithmetic | 9 | 65,042 | 64,006 | -1.6% | 121.50 / 122.16 | 14.65 / 14.77 |
| memory | 3 | 624 | 411 | -34.0% | 12,612.80 / 19,533.20 | 2.02 / 2.04 |
| memory | 9 | 1,811 | 1,612 | -11.0% | 4,306.63 / 4,795.90 | 2.39 / 2.30 |

## Interpretation and limits

The scheduler consumes one CTA from the matched total budget. For memory work,
the observed concurrent/sequential ratios (about 0.66 and 0.89) closely match the
execution-CTA fractions (2/3 and 8/9). That is consistent with losing useful worker
capacity, but does not isolate a device-level cause. Tiny-command regression shows
that command overlap is not sufficient to beat the existing dispatcher. Scheduler
polling, slot atomics, CPU observation cadence and synchronization may contribute;
this matrix does not attribute their individual costs. Arithmetic medians are near
tied and no repeatable useful gain is established.

The workload has equal-sized independent commands, finite batches and one CPU
producer. It does not qualify heterogeneous command lengths, continuous producer
streaming, multi-producer contention, all queue depths, clock-locked performance,
or actual memory-bandwidth saturation. Allocations fitting within eight independent
outputs are a deliberate compatibility condition. No production code was optimized
in response to this run.

## Reproduce

```sh
cmake --build build/pass15-release --target cudmgkrnl_concurrent_benchmark
python3 benchmarks/kernel_api/diagnostics/run_concurrent_matrix.py \
  --output-dir docs/kernel-api/diagnostics/results/concurrent-matrix
```

The benchmark is `benchmarks/kernel_api/concurrent_benchmark.cu`. Raw process JSON,
manifest and summary are in [concurrent-matrix](diagnostics/results/concurrent-matrix/).
All 36 processes passed final-output verification; formatting and diff whitespace
checks passed. Full runtime suites were not rerun for this benchmark-only addition;
the preceding concurrent integration passed full Debug and Release suites.
