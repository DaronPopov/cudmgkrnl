# Kernel API diagnostic benchmarks

Configure an opt-in Release diagnostic build:

```sh
cmake -S . -B build/pass09-diagnostic-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 \
  -DCUDMGKRNL_ENABLE_EXTENDED_STRESS=ON \
  -DCUDMGKRNL_BUILD_DIAGNOSTICS=ON
cmake --build build/pass09-diagnostic-release -j8
```

Run paired production-equivalent and instrumented measurements (same body and parameters):

```sh
build/pass09-diagnostic-release/cudmgkrnl_kernel_api_attribution_benchmark \
  --body minimal --mode resident --n 1 --depth 1 --ctas 1 \
  --iterations 30 --warmup 5 --repetitions 5 --diagnostics off \
  --output minimal-off.json
```

Set `--diagnostics on` for fixed-slot per-command timestamps. Bodies are `minimal`, `arithmetic`, `memory`, and `multi8`; wait policy accepts `fixed` or `adaptive`. `--help` lists all controls. The `--ctas` setting is used for resident execution. Results use the documented `cudmgkrnl.kernel_api.diagnostic.v1` JSON schema; do not compare diagnostic-on performance as production performance.

The isolated synchronization probe is run as:

```sh
build/pass09-diagnostic-release/cudmgkrnl_kernel_api_sync_probe \
  --barriers 1000 --repetitions 20 --output sync.json
```

Details and limitations: [timing methodology](../../../docs/kernel-api/diagnostics/timing-methodology.md) and [boundary inventory](../../../docs/kernel-api/diagnostics/boundary-inventory.md).

PASS 13 compares the production fixed and adaptive wait policies with diagnostics and device
timestamps disabled:

```sh
python3 benchmarks/kernel_api/diagnostics/run_pass13_matrix.py --process-repetitions 3
```

The runner rotates policy order and writes raw JSON plus an order manifest under
`docs/kernel-api/diagnostics/results/pass13/matrix/`. It covers minimal depth 1/8, arithmetic,
memory, multi-buffer, sustained, idle-gap, and one competing `status()` caller. The report records
process and waiter-thread CPU separately. Predictive and deterministic disabled-control modes are
retained only for historical diagnostic comparisons and are not normal production policies.
