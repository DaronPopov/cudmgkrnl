# MAPPER PASS 05 test inventory

This inventory reflects the registered targets and current source tree. CTest resource locks
coordinate CTest processes that use the same lock name; they do not exclude manual invocations,
other build trees configured without the same lock, or unrelated GPU users.

| Category | Executable / entry | Sources and registration | Hardware, bound, hooks, cleanup, concurrency |
|---|---|---|---|
| Host-only contracts | `cudmgkrnl_runtime_host_tests` | `tests/host/runtime_contract_tests.cpp`; `cudmgkrnl_runtime_host` CTest | No GPU expected; no test fault hooks; host process only. No explicit CTest timeout currently. |
| Host-only test-support contracts | `cudmgkrnl_test_support_host_tests` | `tests/host/test_support_tests.cpp`, `src/testing/runtime_test_hooks.cpp`; `cudmgkrnl_test_support_host` CTest | No CUDA device initialization; verifies gate arrival/release and a short configurable timeout. |
| CUDA smoke | `cudmgkrnl_smoke` | `examples/smoke/main.cpp`; CTest in `tests/CMakeLists.txt` | CUDA device required; 60 s CTest timeout, shared resource lock. Runtime smoke path synchronizes before return. |
| GPU Runtime lifecycle/correctness | `cudmgkrnl_runtime_gpu_tests` | `tests/gpu/runtime_gpu_tests.cpp` plus allocation, submission, epoch, dispatcher sources; `tests/faults/recovery_tests.cpp` and `interleaving_tests.cpp`; `cudmgkrnl_runtime_gpu` CTest | CUDA device and memory-pool support; 180 s CTest deadline; same-device resource lock. Test variant includes hooks for allocation/map/launch/query/timeout/recovery/transfer faults and command/exit holds. Runtime drain/shutdown confirms CUDA completion or retains uncertain resources. |
| Fault/interleaving | Same GPU executable | Fault sources listed above; no separate CTest entry | Physical GPU required for device holds; host concurrency is coordinated by gates/latches. Hooks are test-build-only. GPU holds can spin until released; outer process deadline is the hard bound. |
| Runtime mapping correctness | `cudmgkrnl_runtime_mapping_gpu_tests` | `tests/mapping/runtime_mapping_test_main.cpp`, `runtime_mapping_tests.cpp`; CTest `cudmgkrnl_runtime_mapping_gpu` | CUDA device; 90 s timeout; same lock. Checks ordinary/resident operations, recovery, and 1/2/4/8 worker configurations. Uses test fault hooks and a worker hold; scoped cleanup releases the injected hold, while Runtime still establishes completion. |
| Raw mapping compatibility | `cudmgkrnl_mapping_gpu_tests` | `tests/mapping/mapping_gpu_tests.cu`; CTest in root CMake | CUDA device; 60 s timeout; same lock. Raw-pointer ordinary and resident mapping; synchronizes device before checking outputs. No Runtime fault hooks. |
| Public E2E smoke | `cudmgkrnl_e2e --suite smoke` | `tests/e2e/main.cpp`, registry and scenario/support sources; CTest in root CMake | CUDA device; 60 s timeout; same lock. Production Runtime only; scenarios own Runtime and host allocations. E2E catches a scenario failure and stops subsequent scenarios. |
| Public E2E correctness/integration/stress/soak/performance | `cudmgkrnl_e2e --suite ...` | Same E2E entry; manual profiles described in `docs/testing.md` | CUDA device. Not separate CTest registrations and have no internal process deadline. Manual runs require external `timeout`; scenario/iteration counts are bounded by CLI. No child processes. Performance shares GPU and must not overlap GPU correctness. |
| Mapping benchmarks | `cudmgkrnl_mapping_benchmark`, `cudmgkrnl_pass03_benchmark` | `tests/mapping/mapping_benchmark.cpp`, `pass03_benchmark.cpp`; build targets only | CUDA device, no CTest timeout/lock because they are not registered. Benchmark wait uses Runtime's 30 s persistent wait; manual process deadline is required. Do not run alongside tests or each other. |

All registered GPU CTests use the `cudmgkrnl_cuda_device` resource lock and `RUN_SERIAL`. This is
cooperation among CTest participants only, not global GPU ownership. Direct executables and other
build trees can collide. No test executable currently spawns child processes, so there is no
subprocess tree to reap; CTest owns the directly launched test process only.
The default CTest process deadlines are 60 s (smoke/raw mapping/E2E smoke), 90 s (Runtime mapping),
and 180 s (Runtime lifecycle/fault tests). Configure with the positive integer
`CUDMGKRNL_TEST_TIMEOUT_SCALE` to multiply those values for slower hardware.

## Wait and lifecycle audit

- `Runtime::wait()` uses `steady_clock` and a 30 s persistent completion deadline. CUDA stream query
  errors fence the epoch and preserve pins. Ordinary execution uses CUDA stream synchronization,
  which is not safely cancellable by a host timeout thread.
- Persistent activation waits up to 5 s for the kernel active marker. Startup failure publishes
  stop but retains the mapped ring until stream completion is confirmed.
- Dispatcher drain uses a 10 s deadline and CUDA query. A timeout is not treated as kernel exit;
  recovery requires a subsequent successful stream synchronization.
- Test command/exit/worker holds execute device polling loops. Command/exit holds include the host
  test release flag; worker release is explicit. These device loops intentionally have no device
  timeout because a timeout would alter the injected condition. CTest's process timeout bounds the
  executable, while a forced process exit is not represented as graceful stream retirement.
- Test host gates use a 10 s condition-variable deadline. They now throw on timeout instead of
  silently proceeding as if the synchronization occurred.
- The pass03 benchmark's polling uses Runtime completion status and requested sleep policy; its
  sleep is a measurement/backoff parameter, not an acknowledgment of device completion.
