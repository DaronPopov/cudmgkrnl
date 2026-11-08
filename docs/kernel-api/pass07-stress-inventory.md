# PASS 07 stress-test inventory

This inventory was written from the source at PASS 07 starting revision
`6b14c52ae5179472a693e8105f90ba91a31c1a4d`, before adding the stress harness. Source references
are listed below; source remains authoritative if a constant changes.

## Bounded lifecycle capacities

| Resource | Current capacity/representation | Source and behavior |
|---|---|---|
| Host submission queue | `RuntimeConfig::submission_capacity`, default 16, allowed 1–1024 | `src/runtime/runtime.cpp`: checked at `Runtime::start()`, queue vector reserved to capacity, admission rejects at size limit. |
| Submission records | Same configured capacity; record generation is `uint32_t` | `src/execution/submission_records.{hpp,cpp}`: a slot is reusable only after a terminal state and released references; reuse increments generation; exhausted generation is not reused. |
| Mapped command ring | Fixed physical array of 1024 `DeviceCommand` slots; `ring->capacity` is set to `submission_capacity` for each epoch | `src/cuda/persistent_dispatcher.hpp`, `src/runtime/runtime.cpp`: ticket slot uses modulo active ring capacity; active `published-completed` admission remains bounded by Runtime queue capacity. |
| Device tickets | `published`, `completed`, and per-record persistent ticket are `uint32_t`; counters reset with each new ring/epoch | `src/cuda/persistent_dispatcher.hpp`, `src/runtime/runtime.cpp`: submit rejects `published == UINT32_MAX` before increment; no numerical wrap is intended or qualified. |
| Epoch identities/history | Generation is `uint64_t`; history stores at most 64 records, evicting the oldest on insertion | `src/execution/epoch_history.{hpp,cpp}` and `Runtime::Impl` in `src/runtime/runtime.cpp`. Only the current epoch can accept submissions or be drained/recovered. |
| Allocation references | At most eight logical bindings and eight inline distinct references per record; each slot tracks `size_t in_flight` | `include/cudmgkrnl/kernel.hpp`, `src/execution/submission_records.hpp`, `src/runtime/runtime.cpp`: repeated read handles remain logical arguments but are pinned once. |
| Kernel registrations | Fixed 64 entries per Runtime, retained until Runtime destruction | `Runtime::Impl::kernel_registrations` in `src/runtime/runtime.cpp`; device pointers are resolved before an epoch begins. |
| Wait/drain timeouts | Persistent wait 30 seconds; drain 10 seconds; startup confirmation 5 seconds | `Runtime::wait`, `Impl::drain_dispatcher`, and `Runtime::begin_epoch` in `src/runtime/runtime.cpp`; these are fixed Runtime limits, not user-configurable API parameters. |

## Existing validation and fault coverage

- `tests/kernel_api/kernel_api_gpu_tests.cu` covers ordinary/resident developer bodies, typed packs,
  geometry validation, foreign/stale/undersized handles, alias rejection, eight logical bindings,
  repeated handles, in-flight release, resident ring reuse and sequential epochs.
- `tests/kernel_api/kernel_api_resident_fault_tests.cu` covers generic resident wait timeout/query
  failure, drain timeout, recovery synchronization failure, pending shutdown, and queue-capacity
  rejection using the existing test-only hooks.
- `tests/kernel_api/kernel_api_admission_fault_tests.cu` exercises partial allocation-reference
  acquisition rollback and verifies no work is admitted after the injected failure.
- `tests/faults/recovery_tests.cpp` and `tests/faults/interleaving_tests.cpp` cover generic Runtime
  launch/startup/drain recovery and controlled host interleavings. These remain separate from normal
  stress workloads.
- Root CMake registers CUDA tests with `RESOURCE_LOCK cudmgkrnl_cuda_device` and `RUN_SERIAL TRUE`.

## PASS 07 harness plan

The public stress executable will use two developer bodies (two-buffer affine and eight-binding
weighted sum), Runtime-owned allocations, public `submit`/`wait`, mapped built-in descriptors and
SumFloat. It will batch no more than the Runtime capacity, wait each accepted command, compare CPU
oracles at bounded phase boundaries, and drain every epoch before starting another. Fast CTest will
cross the active ring capacity and run a few epoch shapes. Extended mode will target 10,000 ordinary
and 10,000 resident developer submissions plus 1,000 epochs. Soak mode will repeat bounded batches
until its requested duration, periodically reporting counters, process RSS, and Runtime arena stats.
Fault hooks stay in the existing test-only targets.
