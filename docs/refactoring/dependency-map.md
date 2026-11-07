# PASS 01 — Dependency and authority map

This map describes commit `b0bfd7dea9d2937b24eb92374f6f1034b4e34c60`. Solid edges are direct include, call, data, or CMake linkage relationships observed in the checkout. Mermaid arrows point from a caller/consumer toward a dependency.

## Current source dependency graph

```mermaid
flowchart TD
  Public[runtime.hpp\npublic API + handle identities]
  AllocH[include/.../memory/device_allocation.hpp\nCUDA allocation owner]
  Runtime[src/runtime.cpp\nRuntime::Impl + coordination]
  ProbeH[src/runtime_probe.hpp]
  ProbeCU[src/runtime_probe.cu\nprobe + AddFloat kernels]
  RingH[src/persistent_dispatcher.hpp\nshared ring ABI]
  RingCU[src/persistent_dispatcher.cu\npersistent device loop]
  HooksH[src/runtime_test_hooks.hpp]
  Hooks[src/runtime_test_hooks.cpp]
  HostT[host tests]
  GpuT[GPU fault/lifecycle tests]
  E2E[E2E main/scenarios/report]
  Smoke[src/main.cpp + src/cuda/smoke.cu]
  CUDA[CUDA Runtime + CUDA atomics]

  Runtime --> Public
  Runtime --> AllocH
  Runtime --> ProbeH
  Runtime --> RingH
  Runtime -. CUDMGKRNL_TESTING .-> HooksH
  Runtime --> ProbeCU
  Runtime --> RingCU
  Runtime --> CUDA
  AllocH --> CUDA
  ProbeCU --> CUDA
  RingCU --> CUDA
  Hooks --> HooksH
  HooksH -. test-only declarations/friends .-> Public
  GpuT --> Public
  GpuT --> ProbeH
  GpuT --> HooksH
  GpuT --> CUDA
  HostT --> Public
  E2E --> Public
  E2E --> CUDA
  Smoke --> CUDA
```

`runtime_probe.hpp` includes `runtime.hpp`; `runtime.cpp` includes the probe header and also declares the AddFloat launcher locally. There is no textual include cycle. The important coupling is semantic: probe access is a friend of public Runtime/BufferHandle and reaches Runtime's private state. The test-only declarations in `runtime.hpp` are also a source-level dependency, despite being removed from production preprocessing.

## Current CMake target graph

```mermaid
flowchart LR
  CUDA[cudart]
  Runtime[cudmgkrnl_runtime\nproduction]
  RuntimeTest[cudmgkrnl_runtime_test\nrecompiled with test hooks]
  SmokeLib[cudmgkrnl_cuda_smoke]
  SmokeExe[cudmgkrnl_smoke]
  Host[cudmgkrnl_runtime_host_tests]
  GPU[cudmgkrnl_runtime_gpu_tests]
  E2E[cudmgkrnl_e2e]

  Runtime --> CUDA
  RuntimeTest --> CUDA
  SmokeLib --> CUDA
  SmokeExe --> SmokeLib
  SmokeExe --> CUDA
  Host --> Runtime
  GPU --> RuntimeTest
  E2E --> Runtime
  E2E --> CUDA
```

Root `CMakeLists.txt:32-71` compiles the same four runtime implementation units twice for production and test libraries; the latter adds `runtime_test_hooks.cpp` and `CUDMGKRNL_TESTING=1`. GPU tests get `${SOURCE_DIR}/src` include access and compile under the same macro. E2E receives only `tests/e2e` private includes and production runtime linkage. These target boundaries are more architecturally meaningful than the current source directory layout and must survive physical moves.

## Proposed dependency graph

The proposed organization reduces textual/structural coupling while retaining one owner for lifecycle decisions. “Runtime coordinator” remains the only mutator of admission, transition, and cross-domain invariants. Helper modules expose narrow operations and do not independently decide when a resource is safe to reclaim.

```mermaid
flowchart TD
  API[include/cudmgkrnl/runtime.hpp\npublic stable contract]
  Coord[src/runtime/runtime.cpp + runtime_impl.hpp\nsingle Runtime authority]
  Memory[src/memory/device_allocation.hpp/.cpp\nphysical allocation mechanism]
  Kernels[src/cuda/kernels.cu\nordinary/probe launch mechanism]
  RingABI[src/cuda/persistent_dispatcher.hpp\nshared ring protocol]
  Device[src/cuda/persistent_dispatcher.cu\ndevice consumer mechanism]
  TestHooks[src/testing/runtime_test_hooks.*\ntest-only faults/gates]
  Probe[src/testing/runtime_probe.*\ntest-only friend probe]
  Host[tests/host]
  GPU[tests/gpu + tests/faults]
  E2E[tests/e2e]

  Coord --> API
  Coord --> Memory
  Coord --> Kernels
  Coord --> RingABI
  Coord --> Device
  Coord -. test build only .-> TestHooks
  Coord -. test build only .-> Probe
  Device --> RingABI
  Kernels --> CUDA[CUDA Runtime]
  Device --> CUDA
  Memory --> CUDA
  Host --> API
  GPU --> API
  GPU --> TestHooks
  GPU --> Probe
  E2E --> API
```

The final include strategy for test seams is intentionally an implementation detail to decide during PASS 02: either a private `Runtime::Impl` test accessor compiled only into the test variant, or retain the current conditional friend functions but move their declarations out of the public header through an internal access header and consistent test-only compilation. Do not add virtual interfaces, dependency injection, or a generic hook registry. In either case production library symbols and consumer headers must remain free of fault machinery.

## Domain and mutable-state authority map

“Observed by” may include public snapshots and tests; it does not imply mutation authority. Current state is serialized by `Runtime::Impl::mutex` unless marked atomic. Desired ownership after refactor preserves this authority.

| State / transition | Current owner and mutators | Observers / coordination | Invariant and failure behavior | Existing coverage; desired owner |
|---|---|---|---|---|
| Runtime admission (`admitted`), terminal `stopped` | `Runtime::Impl`; `start`, `shutdown`; atomic bool for read access | `is_running`, every public operation | Admission revoked before teardown; shutdown cannot restart | Host lifecycle and GPU shutdown checks; Runtime coordinator |
| Device selection, stream, memory pool | `Runtime::Impl`; start/shutdown and operations select configured device on calling thread | all allocation, transfer, launch, query, drain, cleanup paths | One configured device, one owned stream/pool; only destroy after safe drain | GPU lifecycle/physical tests; Runtime coordinator, with no independent stream owner |
| `transfer_unconfirmed` | `Runtime::Impl`; upload/download set before stream sync; successful sync/shutdown clears | memory ops, submission, epoch begin, stats reject while uncertain | Enqueued async transfer must complete before dependent operations; error is not completion | `test_transfer_confirmation_recovery`; Runtime coordinator |
| Allocation slot generation/state/size/reference count/`DeviceAllocation` | `Runtime::Impl::slots`; allocate, release, submit/release references, reap, shutdown | buffer validation, `arena_stats`, stale/foreign handle checks | Only live generation is usable; pinned buffers cannot be released; retiring slot generation advances only when release completion is confirmed; max generation exhausts slot | GPU allocation, pinning, stale/foreign and pool tests; Runtime owns identity/state, `DeviceAllocation` owns physical pointer/free mechanism |
| Logical bytes and allocation count | `Runtime::Impl`; allocate/release/shutdown | `arena_stats`, budget admission | Never exceed configured logical budget; subtract once at release acceptance; reset at full shutdown | GPU logical accounting; Runtime coordinator. Failure path at allocation readiness needs separate test/analysis |
| Submission record generation/state/references/error | `Runtime::Impl::submissions`; submit, observation, wait/sync/failure/shutdown | status/wait, queue, E2E API | bounded records; reused only terminal and unpinned; stale handle rejected; references held until completion certainty | GPU submit/pinning, fault recovery, public E2E; Runtime coordinator owns transitions |
| Submission queue membership | `Runtime::Impl::queue`; submit, settle, persistent observation, shutdown | capacity, outstanding count, drain/recovery | bounded by submission capacity; cannot drop unresolved GPU work; ordinary/persistent completion use different observation paths | capacity, pinning, fault tests; Runtime coordinator |
| Ring published/completed/stop/kernel_state | Host writes published/stop; device kernel writes completed/kernel_state; `system_load/store` use system-scope acquire/release atomics | Runtime completion observation, drain, recovery; CUDA block consumes commands | ring layout and atomics are shared ABI; stop requires final publication recheck; completion tickets correspond FIFO | dispatcher order, held-command/exit, recovery tests; ring mechanism owns atomic protocol; Runtime owns whether/when to publish/stop |
| Ring allocation, mapping and epoch ownership | `Runtime::Impl`; `begin_epoch`, drain/recovery, shutdown | dispatcher stats and epoch APIs | Ring stays retained until kernel exit is confirmed and commands settled; owner generation must match current epoch | startup/recovery/timeout tests; Runtime coordinator owns lifetime; CUDA mechanism never frees it |
| `commands_published`, `commands_completed`, `kernel_launch_count` | `Runtime::Impl`; publication, completion observation, dispatcher launch | dispatcher stats, epoch-local counters | cumulative dispatcher counters; update once per observed command/launch | epoch replacement/stress, E2E; Runtime coordinator |
| Active epoch generation, `EpochRecord`s, bounded history and exhaustion | `Runtime::Impl`; begin, state helpers, drain/recover, bounded eviction | current/status, submission authority | one current epoch; strictly increasing nonzero generation; history max 64; prior record only evicted by bounded policy | epoch identity/history/transition tests; Runtime coordinator |
| Epoch state/failure | `Runtime::Impl`; startup sets Starting→Active or Failed; drain Active→Draining→Retired; recovery Failed→Retired only after proof | status and dispatcher state derivation | failure is diagnostic and not retirement; failed identity retained for recovery | fault and epoch tests; Runtime coordinator exclusively |
| CUDA completion uncertainty / reference retention | `Runtime::Impl`, `DeviceAllocation`; query/timeout failures leave pins/ring/stream-owned resources intact | wait, drain, shutdown/destructor; host cannot infer kernel exit from timeout | no buffer/ring free or successful completion claim without real confirming synchronization/handshake | recovery and transfer tests; Runtime coordinator, with conservative mechanism support |
| Fault arms, test gates, contention count | `detail::testing` globals in hooks `.cpp`; tests arm/release, runtime test build consumes/checkpoints | GPU test threads | excluded from production target; gate synchronization bounded and joined | GPU interleavings; testing-only owner, not runtime state |
| E2E model, CPU oracle, reports | scenario-local helpers and `harness.hpp`; scenario functions/report writer | CLI runner | public API only; bounded sizes/iterations; fail-fast after scenario error | E2E tests, historical docs; test harness owner |

## Coupling assessment

### Structural coupling that can be reduced

- `runtime.cpp` includes every private representation and performs every operation in one translation unit. A physical move and focused private headers can make dependencies visible before extracting code.
- The internal allocation header is exported in `include/` and makes CUDA headers part of the apparent consumer surface.
- CUDA source units have no single runtime CUDA directory; `runtime_probe.cu` also carries both ordinary AddFloat and probe kernels.
- Test-only probe and fault hooks are textually coupled into the runtime's public class header and into the production runtime source through conditional compilation.
- Test suites are physically monolithic despite separable invariant groups. The public E2E suite is appropriately independent at link/API level.
- Root CMake target definitions directly list source locations and duplicate library composition; source moves will require a controlled source-list update, but no additional library is justified.

### Semantic coordination that must remain

- Allocation generation/reference pinning and submission completion are one safety invariant. A submission's references cannot be released until its device execution settles.
- Submission publication and epoch admission are atomic from the public caller's perspective. The current mutex defines the ordering boundary against drain.
- Epoch state and ring lifetime must change together; `Failed` is not a proof of kernel exit, and `Retired` requires confirmed safe completion/release.
- Device-side system-scope atomic fields and host-side mapped ring use one exact shared structure/layout and acquire/release protocol.
- Stream, pool, allocations, copies, ordinary kernels, and dispatcher kernel share one runtime-owned CUDA ordering domain. Separate files do not mean separate streams or owners.
- Shutdown coordinates all state families, settles or cancels public records conservatively, releases allocations, then destroys pool and stream in safe order.

## Dependency direction rules for future code

1. `include/cudmgkrnl` depends only on stable standard-library types and contains no CUDA implementation headers or testing declarations in the production surface.
2. `Runtime` coordinator may call resource and CUDA mechanisms through private concrete APIs. Those helpers do not call back into public Runtime or mutate Runtime lifecycle independently.
3. `src/memory` owns the device allocation pointer/release mechanism only. Runtime owns slot identity, admission, reference count, logical accounting and the decision to enqueue release.
4. `src/cuda` owns kernel code and the host/device ring ABI/protocol. Device code may publish completion atomics; it never owns/free host ring memory or choose epoch policy.
5. `src/testing` can see internal seams only in the test library. Production targets must not compile hook implementations or require test-only symbols.
6. Public E2E depends on public headers and production target only. Fault tests may depend on internal test headers and test runtime. Host tests need no private include path.
7. Tests observe and drive contracts; they do not create alternate lifecycle policy or add production abstractions solely for test injection.
8. CMake target boundaries reflect public versus fault-injected linkage. A directory move alone must not silently change CUDA compilation flags, architecture, definitions, link dependencies or test isolation.
