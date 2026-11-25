# Resident polling verification — 2026-11-11

Adaptive is the preferred policy for latency-sensitive short resident commands when the caller can dedicate host CPU. Fixed remains the general default; these measurements do not establish a universal adaptive win. This formalizes policy selection, without changing runtime behavior.

## Reproduction and scope

Revision: `a2cba15`. Rebuilt `build/pass11-release` from this checkout with `/usr/bin/cmake --build build/pass11-release -j 4`. Ran:

```sh
python3 benchmarks/kernel_api/diagnostics/run_pass13_matrix.py --output-dir docs/kernel-api/diagnostics/results/polling-verification-20261111 --process-repetitions 3
```

All 48 independent process runs verified outputs successfully. Release diagnostic binary, device timestamps and tracing disabled, fixed/adaptive order rotated, one resident CTA. RTX 3070, CUDA runtime/driver API 13.4; GNOME, Zed, Xwayland and Chrome GPU clients remained active. Clocks were not locked. Per-run GPU/load snapshots and policy order are in the manifest. These are public-Runtime diagnostic-build measurements, not device execution timings or an application workload qualification.

Values are medians of three process summaries. CPU is percent of one core, including competing threads where enabled. Throughput includes the harness submission/wait loop (and intentional gaps in the idle case).

| Case | Fixed completion p50 µs | Adaptive completion p50 µs | Fixed completions/s | Adaptive completions/s | Fixed CPU % | Adaptive CPU % |
|---|---:|---:|---:|---:|---:|---:|
| minimal-d1 | 103.86 | 8.52 | 8841.95 | 53274.8 | 3.95 | 51.81 |
| minimal-d8 | 106.08 | 40.0 | 70449.9 | 113719 | 8.05 | 88.74 |
| arithmetic-d8 | 107.49 | 138.38 | 37875.5 | 37229.3 | 4.84 | 26.34 |
| memory-d8 | 17200.4 | 17202.6 | 232.56 | 232.56 | 1.76 | 2.11 |
| multi-buffer-d8 | 208.31 | 138.92 | 26024.9 | 28104.5 | 4.24 | 24.78 |
| sustained-d8 | 106.14 | 38.14 | 67603.2 | 108484 | 8.6 | 86.9 |
| idle-gap-d1 | 103.66 | 10.46 | 840.69 | 919.71 | 0.68 | 1.31 |
| contended-status-d1 | 117.1 | 17.57 | 11350.3 | 56301.4 | 27.56 | 123.08 |

## Policy contract

Use `RuntimeConfig::WaitPolicy::Adaptive` for short resident work where host-observed latency or sustained small-command throughput is the priority. The existing schedule performs 64 immediate observations, then requests 1, 2, 4, 8, 16, 32 and capped 50 µs sleeps. It resets per wait and does not learn device execution duration. Keep fixed polling available for CPU-sensitive callers and longer work.

Adaptive wins short-command latency and sustained tiny-command throughput in this matrix. Arithmetic p50 regresses; memory latency and throughput tie at this resolution. Consequently neither universal superiority nor a general-default change follows. Host scheduling affects tails; no device speedup is claimed.

Cadence never proves completion. Acquire observation, ticket/epoch/generation qualification, one-time reference retirement, timeout retention and drain/recovery rules remain authoritative. The Runtime mutex still spans waiting; adaptive does not establish concurrent-caller fairness or remove head-of-line blocking. Predictive polling remains diagnostic only.

Raw data: [verification directory](diagnostics/results/polling-verification-20261111/). Summary array entries are case, fixed metrics, adaptive metrics; metric order is completion p50 µs, completions/s, process CPU percent.

## Correctness validation

`/usr/bin/ctest --test-dir build/pass11-release --output-on-failure`: 42/42 passed, zero failed, including physical GPU integration, resident fault coverage and configured Compute Sanitizer checks. No production implementation changed.
