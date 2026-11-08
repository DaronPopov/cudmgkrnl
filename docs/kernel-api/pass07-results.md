# Kernel API PASS 07 results

## Outcome

The stress harness and all configured Debug and Release tests passed on one NVIDIA GeForce RTX 3070
(compute capability 8.6). Extended stress completed more than the target submission and epoch counts.
A 60-second duration-controlled soak completed with passing CPU oracles and no reported submission,
timeout or retirement failures. This qualifies only the exercised RTX 3070 / CUDA 13.4.92 setup; it
does not establish cross-device reliability or numerical ticket-counter overflow behavior.

## Harness and bounded resources

`tests/kernel_api/stress/stress_main.cu` is a CUDA client of public `Runtime`, descriptor, binding,
submission and completion APIs. Normal workloads use no private hooks. The two bodies are an affine
computation with two buffers and two scalars, and a weighted computation with seven inputs, one
output and one scalar (eight logical buffer bindings). Mixed phases also use AddFloat, SAXPY,
ClampedAffine and SumFloat. Every submission is observed using `Runtime::wait()`; resident epochs
are drained before retirement or reactivation; every phase compares downloaded data against an
independent CPU oracle.

The CLI provides fast, extended and duration-controlled soak profiles; ordinary, resident and both
modes; configurable work size, buffers, seed, pattern, submission/epoch counts and epoch length.
The allocation set is bounded to at most 64 data buffers plus a sum output, with a 128 MiB Runtime
arena budget. The Runtime submission capacity and active ring capacity are set to 1024; the mapped
ring has 1024 physical slots. The tested `uint32_t` ticket counters advanced through repeated slot
reuse but were not forced through numerical overflow. Submission-record generations are exercised
through repeated reuse, and the existing API/lifecycle suite remains responsible for stale-handle
and injected-fault assertions.

The inventory of source-derived capacities and existing failure tests is in
[pass07-stress-inventory.md](pass07-stress-inventory.md). No production execution or ownership
algorithm changed in this pass.

## Toolchain and device

- GNU C++ 15.2.0
- CMake 4.2.3, Ninja
- CUDA Toolkit / NVCC 13.4.92; CUDA Runtime API reports 13.4
- Compute Sanitizer 2026.3.0.0
- NVIDIA driver 615.71.09
- NVIDIA GeForce RTX 3070, compute capability 8.6, target `sm_86`
- Linux x86_64

The machine also had Zed and Chrome GPU processes. They were left running. CTest serialized this
project's GPU tests with its existing `cudmgkrnl_cuda_device` resource lock; that lock does not
coordinate external processes. Timing observations therefore are not exclusive-device benchmarks.

## Commands and results

Clean build directories were created with:

```sh
/usr/bin/cmake -S . -B build/pass07-stress-debug -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DCUDMGKRNL_ENABLE_EXTENDED_STRESS=ON
/usr/bin/cmake --build build/pass07-stress-debug -j 4
/usr/bin/ctest --test-dir build/pass07-stress-debug --output-on-failure

/usr/bin/cmake -S . -B build/pass07-stress-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCUDMGKRNL_CUDA_ARCHITECTURES=86 -DCUDMGKRNL_ENABLE_EXTENDED_STRESS=ON \
  -DCUDMGKRNL_SOAK_DURATION_SEC=0
/usr/bin/cmake --build build/pass07-stress-release -j 4
/usr/bin/ctest --test-dir build/pass07-stress-release --output-on-failure
```

The initial Debug configure used the default zero soak setting. The soak was registered separately
with `-DCUDMGKRNL_SOAK_DURATION_SEC=60`, executed, then disabled before the full Debug suite.

| Qualification | Result |
|---|---|
| Debug configured CTest suite | 31/31 passed; 0 failed, skipped or unrun |
| Release configured CTest suite | 31/31 passed; 0 failed, skipped or unrun |
| Debug extended stress | Passed: 12,000 ordinary and 12,999 resident developer submissions, 1,001 epochs, 1,000 allocation churn cycles |
| Debug 60-second soak | Passed: 720,550 total completed commands, 6,756 epochs; 348,816 ordinary and 351,464 resident developer submissions |
| Stress Memcheck | Passed, 0 errors |
| Stress Racecheck | Passed, 0 hazards, 0 errors, 0 warnings |
| Stress Synccheck | Passed, 0 errors |
| External consumer / built-in / fault recovery regressions | Included and passed in both 31-test suites |

Fast CTest used seed `20261108`, 257 logical elements, nine Runtime-owned buffers, both execution
modes, 1,100 configured submissions per path, and six sequential epochs. It completed 1,104
ordinary and 1,108 resident developer submissions (including mixed phases), 34 built-in submissions,
and seven total epochs including the initial long resident epoch. That epoch published more than
1,024 commands, so ring slots were reused. Its CPU oracles matched. Fast stress peaked at 11 live
allocations and 10,284 logical bytes; current device-pool reservation was 33,554,432 bytes.

Extended stress used 10,000 configured submissions per path, 1,000 epoch cycles, work size 257 and
seed `20261108`. Total completed commands were 35,075, with zero failures, unexpected timeouts or
retirement failures. Its oracle comparisons passed after each bounded phase/epoch.

The 60-second soak used the default both-mode batch of 256 submissions, four epoch cycles per
resident batch, work size 257, and seed `20261108`. The final source revision completed 746,059
commands over 6,996 epochs in 60.020 seconds. It recorded 0 failures, 0 unexpected timeouts and 0
retirement failures. Peak live allocations were 11, peak logical bytes were 10,284, and peak device
reservation was 33,554,432 bytes; after release and shutdown, final logical allocation and current
device reservation were both zero. Sampled process RSS was 260,923,392 bytes at the end, after
growing by about 4 MiB from setup. The harness stores at most 200,000 latency samples. This
single-minute run is a soak result for this workload and machine, not a long-duration operational
guarantee.

## Sanitizers and regressions

The stress Memcheck, Racecheck and Synccheck CTest targets run the full fast profile, including the
ring-wrap epoch and mixed generic/built-in path. The complete 31-test Debug and Release suites also
ran the existing Kernel API, resident fault, device-link probe, mapping, reduction, E2E smoke,
external consumer and lifecycle/recovery sanitizer tests. Both suites passed without skips. Fault
coverage includes admission rollback, wait timeout/query failure, drain timeout, recovery
synchronization failure, unresolved shutdown, and subsequent confirmed recovery in the existing
test-only targets. Those injected cases are deliberately separate from normal stress execution.

Latency reports are host-observed submit-to-wait timings and throughput is completed submissions
per wall-clock second. They are not CUDA-event or kernel-only timings and no resident performance
claim is made.

## Remaining boundaries

- Only the RTX 3070 / `sm_86` configuration was tested; no second GPU was available for qualification.
- Numerical overflow of `uint32_t` persistent tickets/counters was not induced.
- The 60-second soak does not establish day-long or production fleet stability.
- External GPU processes shared the device; CTest only serialized this repository's tests.
- The stress run did not allocate near the 128 MiB budget or exhaust device memory.
- Runtime's current wait/drain deadlines remain fixed by implementation and are not stress CLI options.

PASS 07 preserves one Runtime lifecycle and leaves built-in, kernel registration, dispatch and
allocation implementations unchanged. The next useful reliability work is cross-device qualification
on a second supported architecture, followed by separately scoped longer-duration soak automation.
