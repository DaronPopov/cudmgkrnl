# EBU verification and performance harness

`cudmgkrnl_e2e` is the public-API end-to-end and measurement layer for EBU. It is built only when
`BUILD_TESTING=ON` and links to the production `cudmgkrnl_runtime` target. It does not include
`src/`, link the fault-injected runtime library, or receive `CUDMGKRNL_TESTING`; deterministic
fault and device-handshake tests remain in `cudmgkrnl_runtime_gpu_tests`.

## Test layers

| Layer | Target | Source location | Role |
|---|---|---|---|
| CUDA smoke | `cudmgkrnl_smoke` | `examples/smoke/` | Minimal CUDA compiler/device execution check |
| Host contract tests | `cudmgkrnl_runtime_host_tests` | `tests/host/runtime_contract_tests.cpp` | Constructor, invalid descriptor, and pre-admission lifecycle checks |
| CUDA lifecycle/fault tests | `cudmgkrnl_runtime_gpu_tests` | `tests/gpu/runtime_gpu_tests.cpp` | Ring ordering, pinning, deterministic host interleavings, test-only fault recovery, and transfer-confirmation retention |
| Public E2E/measurement | `cudmgkrnl_e2e` | `tests/e2e/` | Runtime, buffer, submission, epoch, stress, resource, and physical performance scenarios |

The GPU source remains a single translation unit in PASS 02; it still contains both lifecycle and
fault scenarios. PASS 04 owns any test-case split. Private CUDA test probes and fault hooks are in
`src/testing/` and are compiled only into the test runtime variant. `cudmgkrnl_e2e` continues to
include only its own harness directory and public Runtime headers, and links only
`cudmgkrnl_runtime`.

At the PASS 08 baseline, the pre-existing Debug suite took about 0.70 seconds and Release about
0.73 seconds on the local RTX 3070; both were 3/3. This is a single baseline observation, not a
stable runtime budget. E2E smoke uses small public-path workloads and is registered in CTest. The
correctness and integration profiles include a 1,048,576-element AddFloat case (about 12 MiB across
three device buffers).

## Build and invocation

The repository presets use Ninja and CUDA architecture 86:

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
build/debug/cudmgkrnl_e2e --list
build/debug/cudmgkrnl_e2e --suite smoke
build/debug/cudmgkrnl_e2e --suite correctness
build/debug/cudmgkrnl_e2e --suite integration
build/debug/cudmgkrnl_e2e --suite stress --seed 20261106 --iterations 2000
build/debug/cudmgkrnl_e2e --suite soak --seed 20261106 --iterations 10000
build/release/cudmgkrnl_e2e --suite performance --warmup 5 --samples 40 \
  --json reports/pass08-rtx3070-baseline.json --csv reports/pass08-rtx3070-baseline.csv
```

If NVCC is not on `PATH`, configure with `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` or set `CUDACXX` to
the full path of `nvcc`. If `cmake` or `ctest` fails with
`ModuleNotFoundError: No module named 'cmake'`, a broken Python wrapper is shadowing the system
tools; invoke `/usr/bin/cmake` and `/usr/bin/ctest`, or put `/usr/bin` before `~/.local/bin` in
`PATH`.
`--list` prints the registered scenarios without querying CUDA. A targeted scenario can be run with
`--scenario NAME`. `--all` selects every scenario, including stress, soak, and performance, so it is
intentionally not the default. Unknown options, suite names, scenario names, and malformed numeric
values fail with a CLI error. A missing CUDA device returns CTest skip code 77; driver/metadata
errors fail instead of being reported as a skip.

The CLI accepts `--seed`, `--iterations`, `--warmup`, `--samples`, `--json`, and `--csv`. Iteration
count is bounded to 1..1,000,000 at parsing and seeded/soak execution is further capped at 100,000
model operations. Warmup is capped at 10,000 and measured samples at 10,000.

## Scenario profiles

- **Smoke**: runtime lifecycle and ordinary AddFloat oracle. Routine development and CTest.
- **Correctness**: smoke plus buffer identity/lifetime, irregular sizes, and persistent submission.
- **Integration**: correctness plus sequential epochs, invalid operations, resource accounting,
  bounded history, shutdown while active, and runtime reinitialization.
- **Stress**: seeded public-operation state machine; default 2,000 operations.
- **Soak**: same bounded model with at least 10,000 operations; default 10,000 and maximum 100,000.
- **Performance**: warmup and sampled runtime, memory, submission, epoch, and throughput metrics.

Stress and soak use a 16 MiB logical arena budget, three 257-float primary buffers and at most one
31-float scratch buffer. Performance uses a 64 MiB logical budget and three 262,144-float buffers
(about 3 MiB device allocation). Correctness scenarios cap their primary allocation at 64 MiB and
use 1,048,576 elements (about 12 MiB). No scenario grows submission capacity beyond 16 or creates
unbounded submission records.

Each GPU CTest uses the `cudmgkrnl_cuda_device` resource lock and `RUN_SERIAL`; the existing smoke and
fault/lifecycle tests use the same lock. Do not run GPU-heavy suites concurrently on the same GPU.
Long manual profiles should have an external process deadline, for example:

```sh
timeout 120s build/release/cudmgkrnl_e2e --suite soak --seed 20261106 --iterations 10000
```

Individual runtime waits are bounded by the public runtime (30 seconds for persistent submission
wait and 10 seconds for dispatcher drain); CUDA calls themselves cannot be safely interrupted by
the harness. If a scenario throws, the runner records the error and stops before starting another
GPU scenario. Runtime destruction conservatively retains unresolved GPU-visible resources; process
exit is the final isolation boundary for uncertain device state.

The transfer-recovery fault hook skips one upload stream-confirmation call after a real async copy
was enqueued. It does not fabricate a successful synchronization or reclaim the allocation. The
test verifies operations remain blocked until a later real `Runtime::synchronize()` succeeds. This
is a host-side injected control-flow failure; an actual CUDA stream-synchronization hardware/driver
failure is not reproduced.

## Scenario registration and extension

`tests/e2e/scenarios.cpp` returns an explicit vector of `Scenario` records. Each entry has a stable
name, category, description, and callable accepting shared CLI configuration. Add a focused function
and one registry entry to extend the suite. Scenario functions own their `Runtime` instances and
host vectors with ordinary C++ scope/RAII. The runner catches exceptions, records them, and
fail-stops after the first scenario failure because a public API error can leave CUDA state
uncertain.

Current scenarios cover runtime lifecycle, ordinary AddFloat, allocation identity and generation
reuse, foreign/stale handles, persistent submissions, epoch replacement, foreign/stale epochs,
completed handle inspection after retirement, bounded epoch history, active shutdown, queue
capacity, invalid dimensions and bounds, release rejection while pinned, public resource counters,
and runtime reinitialization. The public E2E active-shutdown case closes an idle-but-Active
persistent dispatcher; the fault-injected lifecycle suite separately covers shutdown with
outstanding work. Host-side operation history includes the seed, operation index/type,
expected public outcome, observed exception, model labels for buffers/submissions, epoch generation,
and the last 12 operations. The API intentionally keeps buffer/submission slot values opaque, so
the harness does not invent internal handle identities.

## CPU correctness oracle

AddFloat expected values are computed on the CPU as `a[i] + b[i]`; the GPU is never used as its own
oracle. The fixed data pattern includes positive/negative zero, negative values, mixed magnitudes,
and binary fractions. Sizes include 3, 127, 128, 129, 257, 4099, and 1,048,576 elements. Integer-like
results with magnitude below 2^24 require exact equality. Other values use
`abs(actual - expected) <= 1e-6 + 1e-6 * abs(expected)`. A failure reports the first mismatching
index, expected and actual values, element count, and seed.

The large-array scenario found an intermittent transfer/kernel ordering defect in the runtime's
previous default-stream `cudaMemcpy` path. Upload and download now use the runtime-owned stream and
wait for its completion before returning. The large oracle is the regression check for this fix.

## Seeded state model

The operation generator is xorshift64* with multiplier `0x2545F4914F6CDD1D`; seed zero is mapped to
`0x9e3779b97f4a7c15`. Every run starts with a small fixed prefix that exercises invalid input,
ordinary submit/wait, begin epoch, epoch submit/status/drain, and stale identity. Remaining choices
are generated from the seed, then constrained by an independent public-contract model: memory and
ordinary operations are selected only while no epoch is active; epoch submissions require the
current Active identity; completion is required before reusing observed terminal submission
records; drain closes admission and settles accepted work. Expected-invalid operations check the
documented exception category. Reproduce with the same `--seed` and `--iterations`; no replay file
or serialization dependency is needed.

The model intentionally keeps at most one unobserved command at a time so public completion and
record-reuse semantics remain independently checkable. The dedicated capacity scenario verifies
queue saturation. The stress model is a state/lifecycle exercise, not a concurrent throughput test.

## Performance methodology

All host intervals use `std::chrono::steady_clock`. Warmup invocations are discarded. Results
include sample count, minimum, median, nearest-rank p95, maximum, summed sample values, and total
timed duration. JSON retains raw samples. Measurements have explicit boundaries:

- Startup measures `Runtime::start()` after object construction; shutdown measures
  `Runtime::shutdown()`.
- Allocation measures `Runtime::allocate()` including the runtime's pool-readiness synchronization.
  Release measures `Runtime::release()` including its stream drain, but not later asynchronous pool
  reclamation; a separate `synchronize()` follows outside the interval.
- Upload/download measure the synchronous public method with preallocated host input/output arrays.
- Submit-call latency ends when `Runtime::submit()` returns and excludes completion waiting.
- Submit-to-completion starts immediately before submit and ends after `Runtime::wait()` observes
  completion.
- Ordinary and persistent comparisons use the same 262,144-element workload and buffers.
- Throughput measures batches of eight equivalent submissions from first submit through all waits;
  effective bandwidth counts 12 logical bytes per element (two reads and one write), not measured
  DRAM traffic.
- Epoch activation/drain exclude buffer setup; replacement measures drain(A)+begin(B) while the
  same buffers remain allocated.

The workload is checked against the CPU oracle outside timed intervals. No timing threshold affects
CTest. Results are local-device observations and should not be compared across GPU models or
uncontrolled clock/power states as regression guarantees.

## Reports

JSON schema version 1 contains harness/build/runtime metadata, CUDA runtime and driver integer
versions, GPU name and compute capability, suite configuration, per-scenario result/duration/error,
and per-metric boundary, unit, sample statistics, workload dimensions, and raw samples. Git commit
is `null` because the harness does not shell out to Git at benchmark time and no immutable source
revision is embedded by this build. CSV includes only flattened measurements. Both writers create a
temporary sibling and rename it atomically; output errors produce a nonzero process result.

Short JSON shape example:

```json
{
  "schema_version": 1,
  "harness_version": "PASS08",
  "build_configuration": "Release",
  "seed": 20261106,
  "cuda": {
    "runtime_version": 13040,
    "driver_version": 13040,
    "gpu_name": "NVIDIA GeForce RTX 3070",
    "compute_capability": "8.6"
  },
  "scenarios": [{
    "name": "performance",
    "status": "passed",
    "measurements": [{
      "name": "ordinary_submit_to_completion",
      "unit": "ms",
      "sample_count": 40,
      "median": 0.0,
      "p95": 0.0,
      "samples": []
    }]
  }]
}
```

The numbers above illustrate schema only; use a generated report for measurements.
