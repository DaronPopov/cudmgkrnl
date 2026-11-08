# MAPPER PASS 08 correctness matrix

PASS 08 hardens the existing cooperative resident protocol. Production dispatcher and Runtime
behavior are unchanged. The PASS 07 empty-decision acknowledgment remains in
`src/cuda/persistent_dispatcher.cu` between the zero-ticket snapshot and the next dispatch
selection.

## Property matrix

| Property | Existing coverage | PASS 08 coverage | Executable and reproduction | Assertion and failure evidence |
|---|---|---|---|---|
| A. Exactly-once logical execution | PASS 07 bounded per-worker record and CPU oracle | Preserved focused 2-CTA target-index record; full numerical boundary matrix | `cudmgkrnl_racecheck_reproducer --single 2 257 32`; `cudmgkrnl_runtime_mapping_gpu_tests` | Target owner, ticket, scalar bits, logical iteration, one write, full CPU output; first divergent index/value and phase logs |
| B. Command order | Single-stream FIFO and mapped command-prefix coverage | Three operation types over every selected size; 10,000 same-buffer SAXPY commands with independent CPU recurrence | `cudmgkrnl_runtime_mapping_gpu_tests`; E2E seeded stress/soak | Full output and published/completed totals; first divergent index/value |
| C. Dispatch-generation agreement | PASS 07 per-CTA consumed-ticket and retirement trace for up to eight CTAs | Focused trace retained; idle transitions repeated in deterministic 2-CTA test; larger CTA runs use lifecycle and output assertions | Focused reproducer and mapping GPU test | Expected ticket and all traced CTAs retired; command/epoch and last phase are emitted |
| D. Safe completion publication | Delayed nonleader worker hold checks status and epoch completion do not advance | Preserved and exercised by Debug/Release CTest and sanitizer matrix | `cudmgkrnl_runtime_gpu_tests`; `cudmgkrnl_runtime_mapping_gpu_tests` | Submission remains Executing while held; completion advances after release |
| E. Safe command-slot reuse | Bounded Runtime admission and slot-generation tests | 10,000 commands through 16-slot configured ring, batches capped at 16, stale handle rejection | `cudmgkrnl_runtime_mapping_gpu_tests` | Exact published/completed totals, zero outstanding, CPU output matches; reused handle rejected |
| F. Epoch isolation | Sequential epoch, stale epoch, history, and shutdown tests | 100 consecutive mapped epochs alternating empty and one-command epochs, same buffers | `cudmgkrnl_runtime_mapping_gpu_tests`; E2E integration | 100 dispatcher launches, exact command totals, each epoch Retired, CPU output matches |
| G. Collective retirement | PASS 07 CTA phase trace and ordinary retirement checks | Focused per-CTA retirement retained; expanded worker counts verify drain and zero outstanding | Focused reproducer and mapping GPU suite | Every traced CTA retired; epoch status Retired and drain returned |
| H. Conservative fault handling | Injected wait/query/drain/recovery faults, pinning, and worker-hold cleanup | Existing fault tests run in Debug/Release CTest and sanitizer suite | `cudmgkrnl_runtime_gpu_tests`; `cudmgkrnl_runtime_mapping_gpu_tests` | Uncertain completion remains Executing/pinned; recovery is required before completion/release |

## Executed logical work matrix

The Runtime mapping test evaluates independent CPU results for AddFloat, SAXPY, and clamped affine
at every size below with 1, 2, 4, and 8 resident CTAs:

```text
1 7 15 16 31 32 33 63 64 65 95 96 97 127 128 129
255 256 257 511 512 513 777 1023 1024 1025
4095 4096 4097 65535 65536 65537 262144 1048576
```

These cross warp, CTA, resident-grid stride, partial-final-assignment, and large-workload
boundaries. Candidate counts 16, 32, 46, and 64 each run a 257-element SAXPY if Runtime occupancy
validation accepts the grid. All four were accepted on the PASS 08 RTX 3070. Unsupported
candidates are reported with the failed epoch reason and classified as skips, never clamped.

Detailed PASS 07 records support at most eight CTAs. Larger grids therefore use bounded output,
completion, and retirement assertions without additional per-thread trace buffers.

## PASS 07 focused regression

The permanent configuration is 2 resident CTAs, 128 threads per CTA, 257 elements, target index
32, SAXPY alpha `0.5f`. It retains the exact numerical comparison and requires one write from the
expected physical owner, selected ticket/scalar bits, expected logical iteration, and retirement
of both CTAs. Run ordinary correctness before sanitizing:

```sh
timeout -k 2s 60s build/pass08-release/cudmgkrnl_racecheck_reproducer --single 2 257 32
timeout -k 2s 90s /usr/local/cuda-13.4/bin/compute-sanitizer \
  --tool racecheck --error-exitcode 99 \
  build/pass08-release/cudmgkrnl_racecheck_reproducer --single 2 257 32
```

CTest runs the ordinary focused regression only. Expensive sanitizer campaigns are separate; see
[stress methodology](pass08-stress-methodology.md).
