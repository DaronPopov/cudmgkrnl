# Kernel API benchmark

Build with `cmake --build <build-dir> --target cudmgkrnl_kernel_api_benchmark`. The executable uses the public `Runtime`, registered Independent bodies, typed bindings, and host steady-clock timestamps.

```sh
build/release/cudmgkrnl_kernel_api_benchmark --body all --regime both \
  --iterations 200 --warmup 20 --repetitions 5 --depth 8 --ctas 1 \
  --seed 20261108 --output docs/kernel-api/performance/run.json
```

The fixed geometry list is 1, 127, 128, 129, 4,096, 65,537, and 1,048,576 elements. Bodies are `minimal`, `arithmetic` (32 dependent operations per element), `memory` (one float read and one write per element), `multi5`, and `multi8`. `--depth` is bounded by the Runtime's 1,024 entry capacity; repeat the executable for depth and CTA sweeps. The benchmark selects a seeded order for ordinary and resident regimes on each geometry when both are enabled.

Use `--arithmetic-rounds N` to vary the dependent arithmetic body; its default is 32. The selected arithmetic round count is included in output metadata.

Use `--arithmetic-rounds N` to vary the dependent arithmetic body; its default is 32.

JSON schema `cudmgkrnl.kernel_api.bench.v1` separates host admission in microseconds, host-observed per-submission completion latency in microseconds, sustained completed submissions per second, and epoch activation/drain in microseconds. Completion samples are taken after each `wait(handle)` returns. Throughput spans each repetition's submission and wait loop. Device-only per-command timing is not available from the current public API.

The JSON records the GPU, capability, SM count, CUDA driver API and Runtime versions, host compiler, CMake build configuration and seed. Capture `nvidia-smi`, NVCC and CMake details for physical driver, clock, power and system-load context. Clocks are not locked.

## Concurrent command comparison

`cudmgkrnl_concurrent_benchmark` compares production sequential and concurrent
Runtime paths using disjoint outputs at depth eight, adaptive waiting, and matched
total resident CTA counts (including the concurrent scheduler). Build and run the
matrix with `diagnostics/run_concurrent_matrix.py --output-dir <directory>`.
See [results and timing limits](../../docs/kernel-api/concurrent-benchmark-results.md).
