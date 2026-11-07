# MAPPER PASS 06 Racecheck investigation

## Environment and starting state

The investigation started on 2026-11-07 in `/home/daron/cudmgkrnl`, branch `main`, at
`e2555eaa36993b639eec098219673e476df4f40b` (the PASS 05 reference). The only pre-existing
working-tree changes were deletions of four `docs/refactoring/` documents; they were left untouched.
The GPU is an NVIDIA GeForce RTX 3070 (SM 8.6), driver 615.71.09. CUDA is 13.4.92,
Compute Sanitizer is 2026.3.0.0, GCC is 15.2.0, and CMake is 4.2.3. Fresh Debug and Release
build trees used CUDA architecture 86. No cudmgkrnl process was present before testing. The visible
GPU clients were desktop graphics applications; no CUDA compute process belonged to another
workload. No unrelated process was signaled or modified.

## Recorded original discrepancy

The PASS 05 report recorded a Racecheck application mismatch in the Runtime mapping suite at worker
count 2, element 32: actual `1.273438`, expected `3.453125`. It also recorded a separate resident
SAXPY CPU-oracle failure under instrumentation. The original report states zero Racecheck hazards
and clean Memcheck/Synccheck runs. PASS 05's uninstrumented mapping repeat count was 20/20. Its
exact sanitizer executable invocation was not preserved in sufficient detail to reproduce the exact
first value directly.

During this pass, the unchanged `cudmgkrnl_runtime_mapping_gpu_tests` executable was run using:

```sh
timeout 120s build/pass06-release/cudmgkrnl_runtime_mapping_gpu_tests
timeout 120s build/pass06-debug/cudmgkrnl_runtime_mapping_gpu_tests
timeout 180s /usr/local/cuda-13.4/bin/compute-sanitizer --tool racecheck \
  --error-exitcode 99 build/pass06-release/cudmgkrnl_runtime_mapping_gpu_tests
timeout 180s /usr/local/cuda-13.4/bin/compute-sanitizer --tool racecheck \
  --error-exitcode 99 build/pass06-debug/cudmgkrnl_runtime_mapping_gpu_tests
```

Release and Debug uninstrumented runs passed. The two Racecheck runs reproduced numerical failures
with zero hazards: Release reported a two-CTA failure at element 32 (actual `0.546875`, expected
`3.453125`); Debug reported the resident mapped SAXPY oracle failure. These runs establish an
instrumented application discrepancy, not a data race mechanism.

## Focused Runtime-path reproducer

`cudmgkrnl_racecheck_reproducer` uses the existing public Runtime and mapped SAXPY descriptor. Its
fixed binary-fraction inputs and output values are independently calculated on the CPU. It verifies
the output upload/readback before starting the epoch, submits one command, waits, drains, downloads,
and compares every element. Failure diagnostics include operation, sequence/ticket, epoch, CTA
count, logical size/block size, aliasing, alpha, first mismatch, absolute difference, and a small
neighborhood. Phase messages identify setup, submit, wait, drain, and readback boundaries.

The initial focused Racecheck command was:

```sh
timeout 90s /usr/local/cuda-13.4/bin/compute-sanitizer --tool racecheck \
  --error-exitcode 99 build/pass06-release/cudmgkrnl_racecheck_reproducer --repeat 2 24
```

It failed at the first SAXPY prefix (one command, two CTAs, 257 elements), ticket 1, epoch 1,
index 32. Expected was `0.546875`, actual was `-0.90625`, absolute difference `1.453125`; indexes
30 and 31 matched and the mismatch started at 32. Racecheck reported zero hazards. Those exact
binary values rule out ordinary float rounding. The output corresponds to a different effective
arithmetic result, but this observation alone does not identify why.

The same one-command geometry was subsequently run successfully once under Racecheck, Memcheck,
and Synccheck, and in uninstrumented Debug and Release. In a bounded ten-attempt Racecheck repeat,
the first attempt reached completion; the second stopped after the wait phase, at `drain_epoch()`.
The process-level 15-second deadline expired and terminated only the timeout-owned sanitizer/test
process tree. No cudmgkrnl process survived. This demonstrates that an isolated pass does not
qualify the scenario and that instrumented progress is also intermittent.

A broader no-argument reproducer matrix was started with a 180-second process deadline; it expired
before completing its repeated Runtime launches. Therefore no full boundary-size Racecheck matrix
result is claimed.

## Investigated dimensions and current limits

The initial focused workload is 257 logical elements with a logical block size of 128 and two
resident CTAs. This crosses multiple warp, logical-block, and CTA-stride boundaries. The no-argument
mode includes sizes around warp boundaries from 1 through 128, then 129, 255, 256, 257, 777, 1024,
and 4097; it uses one and two CTAs for the small boundary set and two CTAs for larger sizes. It also
checks repeated same-epoch SAXPY prefixes. Only the uninstrumented matrix completed in this pass;
the broad instrumented matrix did not.

The CPU oracle uses exactly representable binary fractions, updates the expected result in command
order, and validates the upload before execution. For the focused single command, the input/output
buffers do not alias. This rules out an initial output upload discrepancy and common oracle-order
mistakes for that case, but does not audit every mixed-operation integration test.

Source inspection found the host writes the command payload before system-scope release publication
of `published`; the device leader acquire-loads that ticket, selects `dispatch_ticket`, and performs
a cooperative grid rendezvous before command work. Workers load the selected ring slot, partition
indexes as `blockIdx.x * blockDim.x + threadIdx.x + k * (gridDim.x * blockDim.x)`, rendezvous after
writes, and the leader release-publishes `completed` before another rendezvous. The host
acquire-observes completion before settling submissions. This is the intended ordering path, not
experimental proof that every instrumented grid makes progress or that the failing execution obeyed
it.

Hypotheses considered include command payload visibility, logical work partitioning, completion
publication, buffer lifetime, host oracle/order, and instrumentation-sensitive cooperative-grid
progress. The clean pre-execution upload readback and exact single-command oracle reject an upload
and ordinary rounding explanation for the observed focused mismatch. The boundary/index-32
association is noteworthy but not proof of warp-specific behavior. Zero Racecheck hazards do not
reject command-publication, cross-CTA, host/device, lifetime, or logical scheduling defects.

No root cause has been established. No production dispatcher change was made because the evidence
is not sufficient to justify one.
