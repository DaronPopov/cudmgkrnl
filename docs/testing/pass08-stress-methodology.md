# MAPPER PASS 08 stress methodology

## Test tiers

| Tier | Entry point | Purpose |
|---|---|---|
| Smoke | CTest smoke names | Fast CUDA and public Runtime check |
| Regression | Full Debug/Release CTest and `cudmgkrnl_runtime_mapping_gpu_tests` | Lifecycle/fault tests plus size, CTA, and idle cases |
| Stress | `cudmgkrnl_runtime_mapping_gpu_tests --stress`; E2E stress at 2,000 and soak at 10,000 | Ring reuse, repeated mapped epochs, and seeded public-operation state model |
| Sanitizer | Explicit Compute Sanitizer commands below | Instrumented protocol and application correctness; not proof for all schedules/devices |

GPU CTest targets retain the `cudmgkrnl_cuda_device` resource lock, serial execution, and finite
CTest deadlines. `CUDMGKRNL_TEST_TIMEOUT_SCALE` multiplies those deadlines. Manual campaigns use
an outer `timeout -k 2s`; expiration is a process timeout, not CUDA retirement evidence.

## Deterministic idle and command-generation stress

`cudmgkrnl_runtime_mapping_gpu_tests` includes a fixed-seed idle-to-active run (seed `0x08c0ffee`)
on two CTAs. It submits immediate work, includes a delayed first command, batches four back-to-back
submissions, inserts reproducible 1–4 ms idle gaps, and leaves a 100 ms final idle period before
drain. It compares all 257 outputs and verifies command accounting and retirement. It does not
depend on a specific host scheduling delay.

The same executable submits 10,000 commands through a Runtime configured with a 16-slot ring and
16 submission records. Batches are capped at 16 and waited, and every result is checked against a
CPU recurrence. This crosses the configured ring 625 times. The test verifies exact
published/completed totals, zero outstanding work, final numerical output, and rejection of a stale
submission handle after record reuse. Ring capacity comes from
`RuntimeConfig::submission_capacity`; fixed backing storage supports up to 1024 slots.

A separate 100-epoch sequence alternates empty epochs and one-command epochs, reuses buffers, and
checks retirement and cumulative launch/completion totals. Existing fault tests cover drain after
no work, completed and pending work, held worker completion, drain recovery, and shutdown with
outstanding work. Host operations stay within the public Runtime contract and mutex.

## Reproduction commands

```sh
timeout -k 2s 300s /usr/bin/ctest --test-dir build/pass08-debug --output-on-failure
timeout -k 2s 300s /usr/bin/ctest --test-dir build/pass08-release --output-on-failure
timeout -k 2s 180s build/pass08-release/cudmgkrnl_runtime_mapping_gpu_tests
timeout -k 2s 180s build/pass08-release/cudmgkrnl_runtime_mapping_gpu_tests --stress
timeout -k 2s 180s build/pass08-release/cudmgkrnl_e2e --suite stress --seed 20261107 --iterations 2000
timeout -k 2s 300s build/pass08-release/cudmgkrnl_e2e --suite soak --seed 20261107 --iterations 10000

timeout -k 2s 300s /usr/local/cuda-13.4/bin/compute-sanitizer \
  --tool racecheck --error-exitcode 99 build/pass08-release/cudmgkrnl_runtime_mapping_gpu_tests
timeout -k 2s 300s /usr/local/cuda-13.4/bin/compute-sanitizer \
  --tool memcheck --error-exitcode 99 build/pass08-release/cudmgkrnl_runtime_mapping_gpu_tests
timeout -k 2s 300s /usr/local/cuda-13.4/bin/compute-sanitizer \
  --tool synccheck --error-exitcode 99 build/pass08-release/cudmgkrnl_runtime_mapping_gpu_tests
```

For 20 focused Racecheck repetitions, repeat the documented `--single 2 257 32` command in a
bounded loop. The default Runtime mapping executable includes mixed operations, idle transitions,
candidate CTA checks, and delayed-worker fault coverage. Its `--stress` mode runs 10,000-command
ring reuse and repeated mapped epochs. Run both modes under a sanitizer to qualify both classes.
Sanitizer reports are separate from application assertions and process status. A zero-hazard
Racecheck report alone is not a correctness pass.

## Configuration and evidence limits

The broad size matrix uses 1/2/4/8 CTAs. Candidate 16/32/46/64 CTA configurations get one focused
257-element correctness and lifecycle command, subject to cooperative occupancy validation.
Detailed worker records remain bounded to eight CTAs. Larger grids use independent CPU output,
command counts, and Runtime retirement state.

The complete logical-size Cartesian matrix is not run with every sanitizer. Instrumented runs cover
the selected multi-CTA boundary and protocol stress suite; ordinary Debug/Release execution covers
all sizes. Counts, unsupported configurations, and failures are recorded in the machine-readable
campaign summary and [results report](pass08-results.md).
