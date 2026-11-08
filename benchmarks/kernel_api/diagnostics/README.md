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

Supported bodies are `minimal`, `arithmetic`, `memory`, and `multi8`; modes are `ordinary` and `resident`; wait policies are `fixed` and `adaptive`. `--help` lists the complete CLI. JSON uses schema `cudmgkrnl.kernel_api.diagnostic.v1`, records environment metadata and correctness status, and distinguishes host timings from device `%globaltimer` samples. The device ring retains at most 1,024 newest command records and reports overwritten record count. Diagnostic-on performance is perturbed and must not be treated as production timing.

The synchronization probe compares equal-count CTA and cooperative grid barriers:

```sh
build/pass09-diagnostic-release/cudmgkrnl_kernel_api_sync_probe \
  --barriers 1000 --repetitions 20 --output synchronization.json
```

See the [measurement methodology](../../../docs/kernel-api/diagnostics/timing-methodology.md), [source boundary inventory](../../../docs/kernel-api/diagnostics/boundary-inventory.md), and [PASS 09 results](../../../docs/kernel-api/pass09-results.md).
