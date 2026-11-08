# EBU verification and performance harness

`cudmgkrnl_e2e` is the public-API end-to-end and measurement layer for EBU. It is built only when
`BUILD_TESTING=ON` and links to the production `cudmgkrnl_runtime` target. It does not include
`src/`, link the fault-injected runtime library, or receive `CUDMGKRNL_TESTING`; deterministic
fault and device-handshake tests remain in `cudmgkrnl_runtime_gpu_tests`.

## Test layers

| Layer | Target | Source location | Role |
|---|---|---|---|
| CUDA smoke | `cudmgkrnl_smoke` | `examples/smoke/` | Minimal CUDA compiler/device execution check |
| External Kernel API consumer | `cudmgkrnl_kernel_api_external` | `examples/kernel_api/` | Two public developer bodies through ordinary and resident modes; CPU oracles, five logical bindings, exported-target and final device-link coverage |
| PASS 07 Kernel API stress | `cudmgkrnl_kernel_api_stress` | `tests/kernel_api/stress/` | Public Runtime ordinary/resident workload, eight-binding body, mixed built-ins and SumFloat, ring wrap, allocation churn, CPU oracles and bounded epoch lifecycle; fast is in CTest, extended/soak are opt-in |
| Host contract tests | `cudmgkrnl_runtime_host_tests` | `tests/host/runtime_contract_tests.cpp` | Constructor, invalid descriptor, and pre-admission lifecycle checks |
| Host test-support tests | `cudmgkrnl_test_support_host_tests` | `tests/host/test_support_tests.cpp` | Test gate acknowledgment and bounded timeout; no CUDA device initialization |
| CUDA lifecycle tests | `cudmgkrnl_runtime_gpu_tests` | `tests/gpu/*.cpp` | Allocation, submission, epoch, and dispatcher invariants; stable runner in `runtime_gpu_tests.cpp` |
| Runtime mapping correctness | `cudmgkrnl_runtime_mapping_gpu_tests` | `tests/mapping/runtime_mapping_tests.cpp` | Typed mapped submissions, fault recovery, all selected work sizes on 1/2/4/8 CTAs, 16/32/46/64 CTA candidates, idle transitions, 10,000-command ring reuse, and 100 mapped epochs |
| PASS 01 mapping compatibility | `cudmgkrnl_mapping_gpu_tests` | `tests/mapping/mapping_gpu_tests.cu` | Isolated raw-pointer ordinary and one-CTA experiment; not Runtime admission |
| Mapping performance | `cudmgkrnl_mapping_benchmark` | `tests/mapping/mapping_benchmark.cpp` | Matched ordinary/resident 128-element admission and completion observations |
| PASS 03 synchronization/scaling benchmark | `cudmgkrnl_pass03_benchmark` | `tests/mapping/pass03_benchmark.cpp` | Host wait policies, device idle backoff, and ordinary/resident worker counts and sizes |
| Injected fault/interleaving tests | `cudmgkrnl_runtime_gpu_tests` | `tests/faults/*.cpp` | Recovery and deterministic host interleavings, linked to the test-only runtime |
| Public E2E/measurement | `cudmgkrnl_e2e` | `tests/e2e/` | Runtime, buffer, submission, epoch, stress, resource, and physical performance scenarios |

GPU lifecycle cases and fault/interleaving cases are separate translation units, while the existing
GPU executable remains the stable runner. Private CUDA test probes and fault hooks are in
`src/testing/` and are compiled only into the test runtime variant. `cudmgkrnl_e2e` continues to
include only its own harness directory and public Runtime headers, and links only
`cudmgkrnl_runtime`.

At the PASS 08 baseline, the pre-existing Debug suite took about 0.70 seconds and Release about
0.73 seconds on the local RTX 3070; both were 3/3. This is a single baseline observation, not a
stable runtime budget. E2E smoke uses small public-path workloads and is registered in CTest. The
correctness and integration profiles include a 1,048,576-element AddFloat case (about 12 MiB across
three device buffers).

MAPPER PASS 05 adds finite CTest process deadlines to registered GPU cases (60 seconds for CUDA
smoke/raw mapping, 90 seconds for Runtime mapping, and 180 seconds for Runtime lifecycle/fault
tests). These are outer containment bounds; they do not prove CUDA work was gracefully retired if a
test process is terminated. Runtime phase waits retain their own monotonic deadlines. See the
[PASS 05 inventory](testing/pass05-test-inventory.md), [process investigation](testing/pass05-process-investigation.md),
[race audit](testing/pass05-race-audit.md), and [results](testing/pass05-results.md).
For slower hardware, configure with `-DCUDMGKRNL_TEST_TIMEOUT_SCALE=2` (or another positive integer)
to multiply all registered GPU CTest deadlines. Direct E2E and benchmark commands use an external
`timeout` value chosen for the requested profile.

PASS 06 adds `cudmgkrnl_racecheck_reproducer`, which checks a single resident SAXPY command through
the public Runtime and compares all output elements against a CPU oracle. The registered focused
CTest case runs two CTAs over 257 elements; invoke it directly with `--single CTA ELEMENTS
[OBSERVED_INDEX]` to select one worker index (32 by default). `--repeat CTA COMMANDS` checks
same-epoch command prefixes, and the no-argument
mode checks warp-boundary sizes plus repeated commands. Each case has phase output so an external
process deadline can identify whether execution stopped during setup, wait, drain, or readback.
PASS 06's mismatch and drain stall were traced in PASS 07 to an unacknowledged empty dispatch
decision: the leader could reuse ticket/exit metadata before every participant had read the prior
zero-ticket decision. The dispatcher now snapshots the decision once and acknowledges the empty
path collectively before the next selection. The focused two-CTA Racecheck case passed 20 bounded
repetitions after the repair. See the [PASS 07 invariants](testing/pass07-synchronization-invariants.md),
[control-flow investigation](testing/pass07-control-flow-investigation.md), [root cause](testing/pass07-root-cause.md),
and [results](testing/pass07-results.md). Finite runs qualify only the tested configuration; they
do not prove race freedom for all devices or schedules.

MAPPER PASS 08 preserves the PASS 07 empty-decision acknowledgment and focused per-worker
Racecheck regression. The Runtime mapping suite now includes the requested 34-size matrix on
1/2/4/8 CTAs, candidate 16/32/46/64 CTA runs subject to occupancy validation, a deterministic
idle/active sequence, 10,000 commands through a 16-slot ring, and 100 sequential mapped epochs.
Sanitizer and stress tiers remain opt-in; the default CTest suite stays bounded. See the [PASS 08
correctness matrix](testing/pass08-correctness-matrix.md), [stress methodology](testing/pass08-stress-methodology.md),
and [results](testing/pass08-results.md). The qualified report distinguishes application output,
exactly-once trace assertions, sanitizer hazards, and process deadlines.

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
build/debug/cudmgkrnl_mapping_benchmark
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
The external Kernel API consumer's base and Memcheck/Racecheck/Synccheck CTest profiles use this
same lock. Its independently installed package build is also exercised from a clean build and
prefix directory; exact commands and results are in
[Kernel API PASS 06 results](kernel-api/pass06-results.md).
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

`tests/e2e/scenarios/registry.cpp` returns an explicit vector of `Scenario` records. Implementations
are grouped under `tests/e2e/scenarios/` by runtime, memory, submission, epoch, stress, and
performance responsibility. Shared CPU oracle and public-runtime fixture helpers are in
`tests/e2e/support/scenario_support.*`; `main.cpp`, `harness.hpp`, and `report.cpp` remain the
runner/report boundary. Each entry has a stable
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
documented exception category. The seed fixes the PRNG inputs, but the full operation trace is not
currently repeatable: public completion observations can vary with GPU timing and change pending
handle filtering. A repeated run still uses the same fixed prefix and model rules, but must not be
presented as an identical trace replay.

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

## Test source organization

- `tests/host/runtime_contract_tests.cpp` uses only the public runtime contract and production library.
- `tests/gpu/runtime_gpu_tests.cpp` remains the stable executable/CLI entry point. Invariant cases live in `allocation_tests.cpp`, `submission_tests.cpp`, `epoch_tests.cpp`, and `dispatcher_tests.cpp`; the shared test-only fixture/check helpers are in `tests/gpu/support/gpu_test_support.hpp`.
- `tests/mapping/runtime_mapping_tests.cpp` has its dedicated `cudmgkrnl_runtime_mapping_gpu_tests` executable and links the test Runtime variant for fault injection. The standalone PASS 01 mapping test has no Runtime integration; both mapping benchmark executables link only the production Runtime.
- `tests/faults/recovery_tests.cpp` and `tests/faults/interleaving_tests.cpp` use the private `src/testing/` hooks through the test runtime only. They are part of `cudmgkrnl_runtime_gpu_tests`, which links `cudmgkrnl_runtime_test`.
- Public E2E scenario registration remains explicit and ordered in `tests/e2e/scenarios/registry.cpp`. Domain implementations are separate translation units. E2E links only `cudmgkrnl_runtime`, and does not receive internal include directories or `CUDMGKRNL_TESTING`.

PASS 09 adds `cudmgkrnl_reduction_gpu_tests`, a public-API physical GPU check for ordinary and
resident SumFloat. It covers 33 input sizes through 1,048,576 elements and resident CTA candidates
1/2/4/8/16/32/46/64, plus an AddFloat→SumFloat ordered sequence. Run it with
`ctest --test-dir build/pass09-debug -R cudmgkrnl_reduction_gpu --output-on-failure`; the test is
GPU-resource locked and has the Runtime timeout. The [PASS 09 results](mapping/pass09-results.md)
records which broader sanitizer, fault, and stress checks remain unqualified.

PASS 10 extends that executable with deterministic phases: `--fault-only`, `--hold-only`,
`--scratch-only`, `--numerical-only`, `--mixed-only`, and `--baseline-only`. Without an option it
runs all phases. The E2E runner now has opt-in `reduction-stress` and `reduction-soak` scenarios,
for example `cudmgkrnl_e2e --scenario reduction-stress --seed 1010 --iterations 2000` and
`cudmgkrnl_e2e --scenario reduction-soak --seed 1010 --iterations 10000`. Soak uses 10,000
commands and alternates empty and populated epochs. Results are in
[`pass10-stress-results.csv`](mapping/pass10-stress-results.csv).

The Release benchmark command is
`cudmgkrnl_reduction_benchmark --mode both --wait-policy fixed --warmup 5 --samples 25 --output docs/mapping/pass10-performance-samples.csv`.
Use `--elements N` and `--ctas N` for a targeted case. It writes raw samples and leaves device-only
time blank because the public Runtime does not expose its owned stream for valid event timing.
See [PASS 10 performance methodology](mapping/pass10-performance.md).

The seeded model body and PRNG are unchanged. A same-seed repeated run can still vary in selected operations when asynchronous completion is observed at a different point and changes the model's pending-handle filtering. This pre-existing reproducibility gap was observed during PASS04 and is documented in `docs/refactoring/pass04-test-inventory.md`; it was not changed as part of file organization.

The performance scenario retains its original upload measurement closure, including the out-of-bounds download check inside the timed closure. Treat that boundary as the existing report contract until a separately scoped measurement change can update baseline comparisons.

## PASS 07 Kernel API sustained stress

`cudmgkrnl_kernel_api_stress` is a separate public-API CUDA workload under
`tests/kernel_api/stress/`. It accepts `--profile fast|extended|soak`, `--mode
ordinary|resident|both`, `--submissions`, `--work-items`, `--buffers`, `--pattern`, `--epochs`,
`--epoch-length`, `--seed` and `--duration-sec`. It waits on each accepted submission and drains
each resident epoch before the next begins. The mixed pattern runs AddFloat, SAXPY, ClampedAffine,
SumFloat and two developer-authored Independent bodies, including an eight-logical-binding body.
Fault injection remains in the existing separate fault-test targets.

Fast stress is registered in CTest and crosses the active 1024-slot ring. Extended stress is
registered by configuring with `-DCUDMGKRNL_ENABLE_EXTENDED_STRESS=ON`. To register a CTest soak,
set `-DCUDMGKRNL_SOAK_DURATION_SEC=600`; direct execution is also supported:

```sh
build/debug/cudmgkrnl_kernel_api_stress --profile extended --seed 20261108
build/debug/cudmgkrnl_kernel_api_stress --profile soak --duration-sec 600 --seed 20261108
```

All stress tests registered with CTest use the existing `cudmgkrnl_cuda_device` resource lock.
Reports contain the seed, build/GPU/CUDA versions, actual submission and epoch counts, wall time,
process RSS, Runtime allocation observations, and host-observed submission-to-completion samples.
Those latency samples do not measure device-only execution time. `uint32_t` ticket counter numerical
overflow is not forced and remains unqualified. See the [PASS 07 stress inventory](kernel-api/pass07-stress-inventory.md)
and [results](kernel-api/pass07-results.md).
