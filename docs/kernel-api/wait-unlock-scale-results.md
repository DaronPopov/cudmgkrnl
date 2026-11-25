# Larger workload and queue-depth sweep

Physical RTX 3070, Release diagnostic build, CUDA 13.4. Existing desktop GPU clients remained active and clocks were not locked. No concurrent builds or test suites ran during this sweep. Every process verified output. Three independent process runs per cell; tables report medians of process summaries, not pooled samples. Raw commands and GPU/load snapshots are in [the manifest](diagnostics/results/wait-unlock-scale/manifest.jsonl).

## Larger commands: pre-unlock versus current

Adaptive polling, 4,194,304 and 16,777,216 elements (4× and 16× the prior test), 24 iterations/process (previously 12), four waiters or one waiter plus status/submit. Before/after order rotated across process repetitions. The saved pre-unlock executable predates submission-observation integration as well; this compares the full host change, not an isolated instruction-level lock cost. One runtime stream and existing resident dispatcher configuration; no GPU execution architecture changed.

| Elements | Scenario | Wait median µs before / after | Competing call median µs before / after | Commands/s before / after |
|---|---|---:|---:|---:|
| 4,194,304 | waiters | 59,714.20 / 32,142.60 | 0.00 / 0.00 | 64.58 / 65.01 |
| 4,194,304 | status | 15,600.90 / 14,111.30 | 15,643.40 / 158.37 | 63.58 / 70.33 |
| 4,194,304 | submit | 14,142.60 / 14,079.70 | 4.20 / 3.67 | 70.11 / 70.48 |
| 16,777,216 | waiters | 228,008.00 / 115,665.00 | 0.00 / 0.00 | 17.53 / 17.54 |
| 16,777,216 | status | 55,914.20 / 60,712.40 | 55,965.90 / 165.52 | 17.85 / 16.44 |
| 16,777,216 | submit | 58,338.20 / 55,933.60 | 3.83 / 3.21 | 17.10 / 17.85 |

Status latency drops markedly at both larger geometries. GPU command throughput changes are much smaller: removing CPU exclusion does not shorten the GPU work. Submit results remain sensitive to which thread starts first. No fairness or device-only speedup is established. Four-waiter latency is per waiter and is not the elapsed time to finish the entire batch.

## Deeper queues: current implementation

Minimal one-element body, one resident CTA, depths 8/64/256, 10,000 commands per repetition, three repetitions/process, 100 warmup commands, three processes/policy, rotated fixed/adaptive order. Tracing and device diagnostics off. This is 90,000 measured commands per policy/depth and 540,000 total, beyond warmup. CPU is percent of one core. This sweep compares polling policies on the current implementation; it does not compare pre/post unlock throughput.

| Depth | Policy | Completion median µs | Commands/s | Process CPU % |
|---|---|---:|---:|---:|
| 8 | fixed | 106.51 | 67,611.60 | 8.70 |
| 8 | adaptive | 38.08 | 112,902.00 | 94.38 |
| 64 | fixed | 326.89 | 110,689.00 | 12.71 |
| 64 | adaptive | 257.29 | 120,058.00 | 96.46 |
| 256 | fixed | 1,076.47 | 118,923.00 | 17.57 |
| 256 | adaptive | 1,064.74 | 113,219.00 | 92.12 |

Higher queue depth changes queue residence time, so per-command completion latency is not directly comparable to depth-1 service latency. Read it with confirmed throughput. These batches submit then wait; they are not a continuous multi-producer admission stress test.

All 54 output-verified processes passed. Formatting and diff whitespace checks passed. No production code changed for this sweep. Reproduce with:

```sh
python3 benchmarks/kernel_api/diagnostics/run_wait_unlock_scale.py \
  --baseline /tmp/cudmgkrnl-concurrency-before-unlock \
  --output-dir docs/kernel-api/diagnostics/results/wait-unlock-scale
```

The baseline executable is a local saved artifact; recreating it elsewhere requires building the pre-unlock source. The script accepts any explicit baseline path.
