# PASS 09 resident diagnostics

Configure and build the opt-in Release targets from the repository root:

```sh
cmake -S . -B build/pass09-diagnostic-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 \
  -DCUDMGKRNL_ENABLE_EXTENDED_STRESS=ON \
  -DCUDMGKRNL_BUILD_DIAGNOSTICS=ON
cmake --build build/pass09-diagnostic-release -j8
```

Run a resident comparison with diagnostics off and on using the same body/configuration:

```sh
build/pass09-diagnostic-release/cudmgkrnl_kernel_api_attribution_benchmark \
  --body minimal --mode resident --n 1 --depth 1 --ctas 1 \
  --iterations 30 --warmup 5 --repetitions 5 --diagnostics off \
  --output resident-off.json
```

Supported bodies are `minimal`, `arithmetic`, `memory`, and `multi8`; modes are `ordinary` and `resident`; wait policies are `fixed`, `adaptive`, `predictive`, and `disabled`. `disabled` is the deterministic 10 us prediction-off control through the same observation seam. Predictor and policy CPU measurements use `--diagnostics off`; `--diagnostics on` still enables per-command device records and materially perturbs some workloads. JSON uses schema `cudmgkrnl.kernel_api.predictive.v1`, includes host completion/CPU/poll metrics and suppresses p99 below 500 samples. `CLOCK_THREAD_CPUTIME_ID` accounting is Linux-specific.

Run the PASS 11 four-policy workload/depth/CTA, idle-gap, sustained and contention matrix from the repository root:

```sh
python3 benchmarks/kernel_api/diagnostics/run_pass11_matrix.py
```

The default output directory is `docs/kernel-api/diagnostics/results/pass11/`. The script runs one benchmark process at a time. See [PASS 11 results](../../../docs/kernel-api/pass11-results.md) for actual values, CPU-versus-latency interpretation and limitations. A predictor hit or miss is only an observation outcome; acquired `completed` state remains the only completion authority.

## PASS 12 attribution tools

The PASS 12 matrix runner rotates policy order and launches three independent processes per workload by default:

```sh
python3 benchmarks/kernel_api/diagnostics/run_pass12_matrix.py --process-repetitions 3
```

It writes verified four-policy JSON runs and an order manifest under `docs/kernel-api/diagnostics/results/pass12/matrix/`. To record bounded predictor decisions for a focused run, pass `--trace on`; the benchmark writes `<summary>.trace.jsonl` after completion. The standalone `cudmgkrnl_kernel_api_host_sleep_probe` compares host `sleep_for` intervals without CUDA; `--competing on` adds one busy CPU worker. See [PASS 12 results](../../../docs/kernel-api/pass12-results.md) and [failure attribution](../../../docs/kernel-api/pass12-failure-attribution.md) for measured outcomes and the host/GPU load procedure.

The device diagnostic ring retains at most 1,024 newest command records and reports overwritten record count. Diagnostic-on device timing is perturbed and must not be treated as production performance.

The synchronization probe compares equal-count CTA and cooperative grid barriers:

```sh
build/pass09-diagnostic-release/cudmgkrnl_kernel_api_sync_probe \
  --barriers 1000 --repetitions 20 --output synchronization.json
```

See the [measurement methodology](../../../docs/kernel-api/diagnostics/timing-methodology.md), [source boundary inventory](../../../docs/kernel-api/diagnostics/boundary-inventory.md), and [PASS 09 results](../../../docs/kernel-api/pass09-results.md).
