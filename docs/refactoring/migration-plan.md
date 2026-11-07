# PASS 01 — Repository modularization and migration plan

This is a proposed behavior-preserving plan for the repository inspected at `b0bfd7dea9d2937b24eb92374f6f1034b4e34c60`. PASS 01 itself changes documentation only. No source path or API is changed here.

## Recommended target tree

```text
cudmgkrnl/
├── CMakeLists.txt
├── CMakePresets.json
├── README.md
├── .clang-format
├── .gitignore
├── include/cudmgkrnl/
│   └── runtime.hpp
├── src/
│   ├── runtime/
│   │   ├── runtime.cpp
│   │   └── runtime_impl.hpp              # only if implementation extraction needs shared private state
│   ├── memory/
│   │   ├── device_allocation.hpp
│   │   └── device_allocation.cpp
│   ├── cuda/
│   │   ├── kernels.cu                    # AddFloat and ordinary runtime probe kernels if probe stays
│   │   ├── persistent_dispatcher.hpp      # exact mapped host/device protocol layout
│   │   └── persistent_dispatcher.cu
│   ├── testing/
│   │   ├── runtime_probe.hpp              # keep only if test-only probe remains justified
│   │   ├── runtime_test_hooks.hpp
│   │   └── runtime_test_hooks.cpp
│   └── ...                                # only focused internal modules justified in PASS 03
├── examples/
│   └── smoke/
│       ├── main.cpp
│       ├── smoke.hpp
│       └── smoke.cu
├── tests/
│   ├── CMakeLists.txt
│   ├── host/runtime_contract_tests.cpp
│   ├── gpu/
│   │   ├── allocation_tests.cpp
│   │   ├── submission_tests.cpp
│   │   ├── epoch_tests.cpp
│   │   └── dispatcher_tests.cpp
│   ├── faults/
│   │   ├── recovery_tests.cpp
│   │   └── interleaving_tests.cpp
│   └── e2e/
│       ├── harness.hpp
│       ├── main.cpp
│       ├── report.cpp
│       ├── support/
│       │   ├── oracle.hpp                 # only if shared by multiple scenario TUs
│       │   └── fixtures.hpp               # only if shared by multiple scenario TUs
│       └── scenarios/
│           ├── runtime_scenarios.cpp
│           ├── memory_scenarios.cpp
│           ├── execution_scenarios.cpp
│           ├── epoch_scenarios.cpp
│           └── performance_scenarios.cpp
└── docs/
    ├── architecture.md
    ├── testing.md
    ├── contracts.md                      # proposed later only after ambiguity decisions
    └── refactoring/
        ├── pass01-inventory.md
        ├── dependency-map.md
        └── migration-plan.md
```

The ellipsis under `src/` is not a proposal for placeholders. PASS 03 should introduce a module only if a concrete existing responsibility can be moved behind a small private API without independent mutation authority. In particular, do not create `allocation_registry.cpp` or `epoch_controller.cpp` by default. The target can remain `Runtime::Impl` plus the existing allocation owner, CUDA mechanisms, and test-only hooks if that is the smallest coherent result.

## Exact current-path mapping

| Current path | Proposed path | Action |
|---|---|---|
| `.clang-format` | same | Retain unchanged |
| `.gitignore` | same | Retain; verify examples/build outputs remain ignored |
| `CMakeLists.txt` | same | Retain root project; update source lists/target membership only in relevant pass |
| `CMakePresets.json` | same | Retain unchanged |
| `README.md` | same | Retain; update links/commands only if later target names change |
| `docs/architecture.md` | same | Retain current history; later link contracts and update only facts affected by completed passes |
| `docs/testing.md` | same | Retain, update test path inventory in PASS 04 |
| `include/cudmgkrnl/runtime.hpp` | same | Retain canonical public umbrella header; no split or API rename |
| `include/cudmgkrnl/memory/device_allocation.hpp` | `src/memory/device_allocation.hpp` | Relocate internal CUDA class out of public include tree |
| `include/cudmgkrnl/smoke.hpp` | `examples/smoke/smoke.hpp` | Relocate sample-only function declaration |
| `src/cuda/smoke.cu` | `examples/smoke/smoke.cu` | Relocate with sample executable |
| `src/main.cpp` | `examples/smoke/main.cpp` | Relocate sample executable source |
| `src/memory/device_allocation.cpp` | same | Retain in memory directory; update include path |
| `src/persistent_dispatcher.cu` | `src/cuda/persistent_dispatcher.cu` | Relocate as CUDA mechanism |
| `src/persistent_dispatcher.hpp` | `src/cuda/persistent_dispatcher.hpp` | Relocate shared host/device protocol header; keep ABI/layout identical |
| `src/runtime.cpp` | `src/runtime/runtime.cpp` | Relocate first; later extract only justified helpers |
| `src/runtime_probe.cu` | `src/cuda/kernels.cu` and/or `src/testing/runtime_probe.cu` | Split ordinary AddFloat mechanism from test-only buffer probe only if CMake/symbol use confirms that boundary; do not duplicate kernels |
| `src/runtime_probe.hpp` | `src/testing/runtime_probe.hpp` | Relocate test seam; production membership is a follow-up target decision |
| `src/runtime_test_hooks.cpp` | `src/testing/runtime_test_hooks.cpp` | Relocate, test target only |
| `src/runtime_test_hooks.hpp` | `src/testing/runtime_test_hooks.hpp` | Relocate, test target only |
| `tests/CMakeLists.txt` | same | Retain test registration file, update source/test names |
| `tests/e2e/harness.hpp` | `tests/e2e/harness.hpp` | Retain shared harness contract; move only to `support/` if useful and update includes consistently |
| `tests/e2e/main.cpp` | same | Retain runner |
| `tests/e2e/report.cpp` | same | Retain cohesive report writer |
| `tests/e2e/scenarios.cpp` | `tests/e2e/scenarios/{runtime,memory,execution,epoch,performance}_scenarios.cpp` | Split by scenario domain; share only repeated CPU oracle/fixtures that are truly common |
| `tests/runtime_gpu_tests.cpp` | `tests/gpu/{allocation,submission,epoch,dispatcher}_tests.cpp` plus `tests/faults/{recovery,interleaving}_tests.cpp` | Split tests by invariants and fault access; preserve aggregate CTest entry or deliberately register focused targets |
| `tests/runtime_host_tests.cpp` | `tests/host/runtime_contract_tests.cpp` | Relocate/rename only |

### Proposed retained and extracted implementation

- **Retain unchanged in behavior:** public `Runtime` signatures and handle layouts; one production runtime target; one test runtime target; exact ring capacity/fields/atomics; one active epoch; fixed resource bounds; CUDA launch geometry; transfer semantics; submission states and current admission rules.
- **Relocate only:** private allocation header, runtime implementation, persistent ring files, probe/test hooks, sample code, tests.
- **Candidate implementation extraction (PASS 03, not PASS 02):** internal allocation handle validation/reference pin helpers; bounded submission record/queue operations; epoch history/state helper functions. Extract only if they use narrow methods on coordinator-owned state and cannot independently perform lifecycle transitions.
- **Do not extract by default:** allocation registry class, epoch controller class, CUDA backend interface, dispatcher interface hierarchy, queue abstraction, global runtime context, service locator, callback/event system.
- **Consolidate:** likely none initially. `runtime_probe.cu` currently combines AddFloat and probe kernel implementation, so possible separation is by production versus test membership, not consolidation. Keep reporting concerns in `report.cpp`.
- **Split:** runtime source only after move and dependency inventory; GPU tests and E2E scenario source during PASS 04.

## Ordered passes

### PASS 01 — Inventory and blueprint (this pass)

- **Objective:** Capture exact revision, architecture, dependencies, ownership, ambiguities, destination tree and sequence.
- **Files affected:** `docs/refactoring/pass01-inventory.md`, `dependency-map.md`, `migration-plan.md` only.
- **New paths:** those three documents.
- **Old paths removed:** none.
- **Implementation/API/behavior:** none.
- **Coverage:** static source/CMake/docs/test harness inspection; no runtime tests required for docs-only pass.
- **Rollback:** remove only these three new files if the report is rejected; preserve pre-existing changes (the initial tree was clean).
- **Complete when:** documents identify exact SHA/tree, all relevant files and state owners, current/proposed graphs, migration map, ambiguities, baseline commands, no source edits.

### PASS 02 — Physical source organization

- **Objective:** Make paths express public/private, runtime, memory, CUDA mechanism, demo, and test-only placement without changing semantics.
- **Exact files affected:** `CMakeLists.txt`; moved `include/cudmgkrnl/memory/device_allocation.hpp`; moved `include/cudmgkrnl/smoke.hpp`, `src/cuda/smoke.cu`, `src/main.cpp`; moved `src/runtime.cpp`, `src/persistent_dispatcher.{hpp,cu}`, `src/runtime_probe.{hpp,.cu}`, `src/runtime_test_hooks.{hpp,.cpp}`; moved test files; `tests/CMakeLists.txt`; include references in those moved files; `README.md`/`docs/testing.md` only if paths or commands change.
- **New paths:** those in target tree and exact map above. Do not add helper modules in this pass.
- **Old paths removed:** the mapped source paths after successful move; public `runtime.hpp` and docs remain.
- **Expected implementation changes:** path/include/source-list changes only. Consider making runtime probe CUDA source test-only if confirmed sole usage; if doing so requires touching `runtime.hpp` hook/friend declarations, keep that small isolated boundary cleanup in this pass only if production API/ABI remains unchanged. Otherwise defer.
- **Public API impact:** none intended. `runtime.hpp` remains the public entry point. `smoke.hpp` is sample-only, but removal from public include path is a source-compatibility change for anyone using the undocumented standalone `add_one`; preserve a forwarding compatibility header for one transition if external consumers exist, otherwise document removal. Runtime API symbols unchanged.
- **Behavior preservation:** identical source semantics, C++/CUDA standards, CUDA architecture, compile definitions, target link graph, fault hooks only in test variant, E2E only production runtime. No state or synchronization edits.
- **Required coverage:** configure/build Debug and Release; run CTest on available GPU; `BUILD_TESTING=OFF` production configure/build; E2E `--list`; inspect `compile_commands.json`/target source membership to verify test hooks absent from production and ring C++/CUDA layout identical. Record actual skip vs run results.
- **Rollback:** revert path moves and matching CMake/include edits as one commit/pass; do not touch generated build artifacts or unrelated files.
- **Completion:** no behavioral diff beyond paths/includes/build membership; all baseline checks pass with same skip semantics; public header compile and production link succeed.

### PASS 03 — Internal runtime decomposition

- **Objective:** Reduce `runtime.cpp` responsibility concentration while retaining one authoritative Runtime coordinator and one mutex/fencing domain.
- **Exact files affected (actual):** `src/runtime/runtime.cpp`, new `src/execution/submission_records.{hpp,cpp}` and `src/execution/epoch_history.{hpp,cpp}`, `CMakeLists.txt`, `docs/architecture.md`, and this execution record.
- **New paths (actual):** the two private bookkeeping modules under `src/execution/`. No `runtime_impl.hpp`, allocation module, or epoch controller.
- **Old paths removed (actual):** nested submission record and epoch record/history definitions and lookup/reservation code from `runtime.cpp`; no source paths removed.
- **Expected implementation changes (actual):** `SubmissionRecords` owns bounded record storage, reusable slot selection, and stale identity checks. `EpochHistory` owns monotonic identity allocation, bounded history storage, and lookup. Runtime retains device, stream, pool, admission, epoch state transitions, lock ownership, buffer pins, completion observation, cross-domain decisions, and recovery. No callbacks/virtuals/DI.
- **Public API impact:** none. Resolve or defer unscoped submit authority and epoch snapshot freshness as explicit separate contract decision; do not silently change.
- **Behavior preservation:** generation checks, error categories where documented, queue capacity, current submit overload behavior, pinned references, async uncertainty retention, epoch transitions, cleanup order unchanged.
- **Required coverage (actual):** Fresh Debug and Release configure/build/CTest; public E2E smoke/correctness/integration; fresh `BUILD_TESTING=OFF`; standalone public-header consumer compile/link; production symbol inspection; CTest and E2E registration comparison; same-GPU bounded Release performance run before/after. CTest and E2E GPU runs used the RTX 3070.
- **Rollback:** extract one invariant family at a time; retain original path/revert each small commit if focused tests or review identify changed transition behavior.
- **Completion (actual):** achieved for this bounded extraction. Runtime remains the sole lifecycle coordinator; helper dependencies are acyclic and contain no CUDA operations; Debug/Release CTest and E2E passed with zero skips; production archive contains no test probe/hook symbols. See [`pass03-decomposition.md`](pass03-decomposition.md) for complete state/method mapping, commands, measurements, and remaining questions.

### PASS 03 execution record — complete

Implemented at starting commit `6ab99b1e56284841dc0f3f4d7a9fd8ed30145e63` on `main`, initially
clean. PASS 03 remains uncommitted in the working tree. The runtime implementation decreased from
1,122 lines / 53,971 bytes to 1,064 lines / 51,437 bytes. Four private source/header files were
added for `SubmissionRecords` and `EpochHistory`; together they make the explicit bounded helper
APIs visible, while the runtime coordinator retained lifecycle authority. Both modules are compiled
into the existing production and testing runtime libraries. No target, test name, public API,
kernel, persistent-ring field, synchronization operation, or test source changed.

Fresh Debug and Release CTest each passed 4/4, failed 0, skipped 0, on an RTX 3070 (SM 8.6) with
CUDA 13.4.92 and GNU 15.2.0. E2E smoke passed 2/2, correctness 5/5, integration 10/10. A fresh
Release `BUILD_TESTING=OFF` build and a separate C++20 public-header consumer link passed. The
production archive retains `launch_add_kernel` and has no probe or testing symbols. `--list` output
and all four CTest registrations matched the PASS 02 build.

The pre/post Release performance profile used the same GPU, PASS08 harness, seed 12345, five
warmups, and 40 samples. It passed in both cases. Selected medians show no clear regression, but the
single comparison is noisy and is not evidence of a performance gain; raw observations and limits
are recorded in `pass03-decomposition.md`. The only command setup failure was a temporary consumer
link using bare `-lcudart`; the corrected consumer used CMake `CUDA::cudart` and passed.

Deviation from candidate plan: only epoch history and submission record bookkeeping were extracted.
Allocation slots/reclamation remain in Runtime because pin release, `DeviceAllocation` free
completion, and generation advancement require coordinator authorization. The allocation-readiness
synchronization failure remains unresolved and unchanged. No new tests were needed because existing
GPU/E2E cases already cover generation exhaustion, 64-entry history eviction, reuse, pinning,
completion counts, fault recovery, and shutdown with outstanding work. No critical correctness
issue was found that blocks the structural result. PASS 04 remains test organization only.

### PASS 04 — Test organization

- **Objective:** Make test location and translation units express host API, GPU invariant, injected fault, and public E2E roles.
- **Exact files affected:** `tests/CMakeLists.txt`, `CMakeLists.txt`; `tests/runtime_host_tests.cpp`; `tests/runtime_gpu_tests.cpp`; `tests/e2e/scenarios.cpp`; possibly `tests/e2e/harness.hpp`; test-only headers/sources under `src/testing`; `docs/testing.md`.
- **New paths:** host/gpu/faults and E2E scenario/support paths in target tree.
- **Old paths removed:** original monolithic GPU/scenario files when all cases have a destination.
- **Expected implementation changes:** move test functions and share fixtures/oracle only where genuinely used by multiple TUs; maintain stable scenario names/CLI and test exit/skip codes. No production behavior changes.
- **Public API impact:** none. E2E continues production-only; fault tests remain private test build.
- **Behavior preservation:** same test cases, scenarios, seeds, bounds, synchronization gates, output/report schema, CTest serialization/resource lock.
- **Required coverage:** compare old/new test and scenario inventories; run focused executables, CTest Debug/Release, E2E `--list`, smoke/correctness and one deterministic stress profile; confirm no fault-only symbol in production library.
- **Rollback:** split by one test family per commit; straightforward file move/cherry-pick reversal.
- **Completion:** no test lost/duplicated; CTest listing and public scenario names preserved; fault/E2E isolation verified from link commands.

### PASS 05 — Boundary verification and qualification

- **Objective:** Review final contracts, dependency direction, state authority, API stability, lifecycle and measured performance against baseline.
- **Exact files affected:** `docs/architecture.md`, `docs/testing.md`, `docs/contracts.md`, refactoring docs; implementation files only for narrowly approved defects discovered and tracked separately (not bundled as structure fixes).
- **New paths:** `docs/contracts.md` only if ambiguity decisions establish durable contracts; no new runtime modules by default.
- **Old paths removed:** none expected.
- **Expected implementation changes:** ideally none in this audit pass; any correctness fix becomes a separately scoped change after reproducer and invariant test.
- **Public API impact:** no implicit change; contract changes require distinct review and compatibility decision.
- **Behavior preservation:** characterize one-active-epoch, ownership, boundedness and uncertainty semantics; compare physical performance methodology on same GPU/configuration when available.
- **Required coverage:** fresh Debug/Release CTest and E2E; production build; GPU info and CUDA/driver versions; targeted fault/soak; performance before/after on same device with raw samples and stated boundaries. No benchmark claim without current evidence.
- **Rollback:** documentation can be reverted independently; implementation fixes remain separately reviewable commits.
- **Completion:** each dependency edge justified, no public leak/test contamination, risks and any behavior deltas documented; evidence distinguishes host tests from physical device execution.

## CMake migration plan

1. Keep one public production library `cudmgkrnl_runtime` and one fault-injected test library `cudmgkrnl_runtime_test`; do not create per-domain CMake libraries merely to mirror folders.
2. Keep explicit C++20/CUDA C++20 settings and `CUDMGKRNL_CUDA_ARCHITECTURES` on every target compiling CUDA. Preserve `CUDA::cudart`, PIC setting, and public include path `include/`.
3. Update source paths in the two runtime libraries atomically. Common source composition should be factored only if it makes the production/test difference clearer; avoid clever target abstraction.
4. Evaluate whether `runtime_probe.cu` belongs only to the testing target: current tracked usage is `tests/runtime_gpu_tests.cpp` calling `detail::launch_runtime_buffer_probe`; no public API or E2E caller exists. If removed from production, verify no exported consumer expects this undocumented detail symbol. Add no replacement public kernel API.
5. Keep `runtime_test_hooks.cpp` and `CUDMGKRNL_TESTING=1` private to the test library. The GPU test executable needs its private internal include directory and macro; E2E must not receive either.
6. Relocate smoke executable/library together. If moved to `examples/`, retain a simple `cudmgkrnl_smoke` build/test target and same GPU CTest lock/skip behavior. Do not conflate demo kernel with runtime AddFloat kernels.
7. Preserve test registration in CTest and its `SKIP_RETURN_CODE 77`, `RESOURCE_LOCK cudmgkrnl_cuda_device`, `RUN_SERIAL`, and timeouts.
8. Verify actual target sources/definitions with generated build metadata, not just CMake text.

## Compatibility and acceptance criteria

- `include/cudmgkrnl/runtime.hpp` remains canonical; no handle layout, method signature, enum value, default config, symbol namespace, or semantics change in PASS 02.
- `DeviceAllocation` has no public consumer documented, but its header was physically under public include root. Before removing/moving that include path, search all repository references and decide whether a short forwarding header is warranted; do not preserve an implementation-only CUDA include in public API indefinitely by accident.
- `smoke.hpp` is a public-path declaration for a sample function. Its relocation may break callers outside this repository. Search repository and README. If external compatibility is required, maintain a deprecated forwarding declaration or explicitly version the removal; otherwise make the sample header private while noting this narrow source-level compatibility decision.
- Baseline commands from `docs/refactoring/pass01-inventory.md` should be executed for PASS 02 with current CUDA compiler selection. Report passed, failed, skipped and unrun checks separately.
- `git diff --check` passes. Changed paths are only expected moved files, their include/build references, and necessary docs. No generated report/build output is committed.
- Compare public API header preprocessor output or a consumer compile before/after; production target contains no fault hooks; E2E links production runtime only.
- No GPU assertion, timeout, stream query error or failed synchronization is interpreted as proof of kernel exit.
- No increase in submission capacity, epoch history, ring bounds, active epoch count, streams, pools, workload operations, or scheduler regimes.

## Risk assessment and rollback

| Risk | Level | Control |
|---|---|---|
| Moving internal headers changes include resolution or accidentally widens consumer include roots | Medium | Use explicit private include roots; compile production and tests; inspect compile commands and public header standalone compile |
| CMake source move drops a CUDA TU, macro, architecture setting, or link dependency | High | Update lists in one commit; inspect generated target metadata; build production and testing variants |
| Ring header moves or test macro changes its host/device layout | High | Keep byte-for-byte protocol declaration initially; compile `.cu` in both variants and retain device handshake/recovery tests |
| Extracted allocation/submission/epoch helpers create duplicate lifecycle authority | High | PASS 02 performs no extraction; PASS 03 keeps one Runtime owner/mutex and extracts one invariant family at a time |
| Test split loses fault/scenario coverage or changes scenario names | Medium-high | Inventory every test function/scenario registration before moving; compare registration lists and execute focused profiles |
| Removing sample/detail public include path breaks an external user | Medium | Treat `runtime.hpp` as stable; explicitly decide compatibility for `smoke.hpp` and `DeviceAllocation`; use forwarding header if needed |
| Refactor accidentally changes uncertain-completion cleanup | Critical | Preserve behavior and failure edges exactly; review each cleanup path against stream/kernel completion proof; fault tests remain mandatory |
| Existing allocation readiness failure leaves an allocating slot/accounting after sync failure | Medium, unresolved | Separate investigation with deterministic failure seam or safe reproduction; do not alter in physical move; prioritize before PASS 03 allocation extraction |

Rollback is pass-local. PASS 02 should be a pure move/build pass with no behavior changes. PASS 03/04 should use small commits, allowing a single extracted domain or test split to be reverted without undoing earlier verified path organization. Preserve the original clean source snapshot/branch history; do not remove build caches or unrelated files as part of these passes.

## Exact PASS 02 scope

PASS 02 is **physical source organization only**:

1. Move `Runtime` implementation under `src/runtime/`.
2. Move `DeviceAllocation`'s header from `include/` to `src/memory/`.
3. Put persistent dispatcher host/device files and runtime CUDA kernels under `src/cuda/` consistently; decide whether test probe CUDA code can be test-only based on current reference search.
4. Move conditional fault and probe implementation headers/sources under `src/testing/` while retaining the separate test runtime build boundary.
5. Move `main.cpp` and the standalone smoke kernel/header together under `examples/smoke/`.
6. Move host/GPU test paths into the role-based test tree; do not split test functions or change assertions in PASS 02 unless a path-local CMake source list requires it. E2E scenario splitting is PASS 04.
7. Update CMake source paths and private include roots; preserve all target names, definitions, compile standards, CUDA architecture, linkage, CTest names, skip rules, resource lock and serial execution.
8. Update documentation paths only when necessary to avoid stale references.

PASS 02 explicitly does **not** extract new runtime classes, add module interfaces, change public Runtime contracts, resolve implicit persistent authorization, refresh `epoch_status()`, change locks/waits, alter allocation/recovery semantics, modify kernel behavior, or reorganize test cases semantically. It is independently implementable and should land only after this blueprint is reviewed.

## PASS 02 execution record — complete

Executed on branch `main`, based on PASS 01 commit `6ea3b2c20d20e2cdb79169f876c3f4066b5f54fd`. The worktree was clean before implementation. PASS 02 changed paths, CMake source membership, private probe declaration visibility, and documentation references; `Runtime` methods and behavior were not edited. No PASS 03 decomposition was started.

### Final physical layout

```text
include/cudmgkrnl/
├── runtime.hpp
└── smoke.hpp                         # declaration-only compatibility header
src/
├── cuda/
│   ├── kernels.cu                    # ordinary AddFloat launcher
│   ├── persistent_dispatcher.hpp
│   └── persistent_dispatcher.cu
├── memory/
│   ├── device_allocation.hpp
│   └── device_allocation.cpp
├── runtime/
│   └── runtime.cpp
└── testing/
    ├── runtime_probe.cu              # test-only probe kernel
    ├── runtime_probe.hpp
    ├── runtime_test_hooks.cpp
    └── runtime_test_hooks.hpp
examples/smoke/
├── main.cpp
├── smoke.cu
└── smoke.hpp
tests/
├── CMakeLists.txt
├── e2e/                              # unchanged, public API only
├── gpu/runtime_gpu_tests.cpp         # moved intact; fault cases remain in this unit
└── host/runtime_contract_tests.cpp  # moved intact
```

### Completed path changes

| Old path | Current path | Result |
|---|---|---|
| `src/runtime.cpp` | `src/runtime/runtime.cpp` | Moved; no lifecycle/helper extraction |
| `include/cudmgkrnl/memory/device_allocation.hpp` | `src/memory/device_allocation.hpp` | Moved to private source tree; no compatibility shim because the type is explicitly runtime-only and exposes CUDA implementation types |
| `src/persistent_dispatcher.hpp` | `src/cuda/persistent_dispatcher.hpp` | Moved byte-for-byte; SHA-256 before and after `28c85cb7deab4282c06ad1218be469fd64af3cc7846e9a6a001d2f95c653032f` |
| `src/persistent_dispatcher.cu` | `src/cuda/persistent_dispatcher.cu` | Moved byte-for-byte |
| AddFloat portion of `src/runtime_probe.cu` | `src/cuda/kernels.cu` | Relocated without changing its 128-thread launch calculation or kernel arithmetic; remains in both runtime variants |
| Probe portion of `src/runtime_probe.cu` | `src/testing/runtime_probe.cu` | Test-only CUDA probe launch, built only in the fault-injected target |
| `src/runtime_probe.hpp` | `src/testing/runtime_probe.hpp` | Moved; guarded by `CUDMGKRNL_TESTING` |
| `src/runtime_test_hooks.hpp` | `src/testing/runtime_test_hooks.hpp` | Moved; still test-only |
| `src/runtime_test_hooks.cpp` | `src/testing/runtime_test_hooks.cpp` | Moved; still test-only |
| `src/main.cpp` | `examples/smoke/main.cpp` | Moved unchanged |
| `src/cuda/smoke.cu` | `examples/smoke/smoke.cu` | Moved unchanged |
| `include/cudmgkrnl/smoke.hpp` | `examples/smoke/smoke.hpp` | Demo declaration moved; original public path restored as a declaration-only compatibility header |
| `tests/runtime_host_tests.cpp` | `tests/host/runtime_contract_tests.cpp` | Moved intact |
| `tests/runtime_gpu_tests.cpp` | `tests/gpu/runtime_gpu_tests.cpp` | Moved intact; not split in this pass |

The non-Runtime probe declaration/friend and the test friends in `runtime.hpp` are now visible only when `CUDMGKRNL_TESTING` is defined. The probe CUDA kernel/header are under `src/testing/`; the small friend wrapper that resolves buffers through private `Runtime::Impl` remains conditionally compiled in `src/runtime/runtime.cpp`, because moving it independently would require exposing/splitting `Runtime::Impl` (PASS 03 scope). No public `Runtime` method, handle, enum, or data contract changed. The production archive no longer contains `launch_runtime_buffer_probe`, `launch_probe_kernel`, or `detail::testing` symbols. `launch_add_kernel` remains present in the production archive. E2E sources, registration names, and target linkage were unchanged.

### CMake and compatibility decisions

- Kept all target names: `cudmgkrnl_cuda_smoke`, `cudmgkrnl_smoke`, `cudmgkrnl_runtime`, `cudmgkrnl_runtime_test`, `cudmgkrnl_runtime_host_tests`, `cudmgkrnl_runtime_gpu_tests`, and `cudmgkrnl_e2e`.
- Kept the C++20/CUDA C++20 settings, architecture 86, CUDA Runtime linkage, PIC properties, test definitions, CTest names, skip return code 77, resource lock, serialization and timeout properties.
- Added private `src/` includes for the runtime targets and `src/testing/` for the GPU test executable. E2E still receives only its harness include directory and links only the production runtime.
- Production target sources are now `src/runtime/runtime.cpp`, `src/cuda/kernels.cu`, `src/cuda/persistent_dispatcher.cu`, and `src/memory/device_allocation.cpp`. The test variant adds `src/testing/runtime_probe.cu` and `src/testing/runtime_test_hooks.cpp`.
- `DeviceAllocation` has no compatibility wrapper: it is marked runtime-only, has no documented consumer contract, and the repository has no use outside the runtime. The smoke declaration retains its old include path for source compatibility.
- The single GPU test source remains under `tests/gpu/`; separating its fault/recovery cases into `tests/faults/` is deferred to PASS 04 so this pass does not split test logic.

### Verification record

Environment: NVIDIA GeForce RTX 3070, SM 8.6; GNU 15.2.0; NVCC 13.4.92; CUDA Toolkit 13.4. All build directories were fresh under `/tmp`; no tracked build products or reports were written.

Before the moves, the following baseline commands were run for both `debug` and `release` (with the matching build directory):

```sh
PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-before-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-before-debug
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass02-before-debug --output-on-failure
```

The Release run used `/tmp/cudmgkrnl-pass02-before-release` and `-DCMAKE_BUILD_TYPE=Release`. Both configurations built successfully and CTest passed 4/4, 0 failed, 0 skipped. On the Debug binary, `--list` succeeded; E2E smoke passed 2/2 scenarios, correctness 5/5, and integration 10/10. A fresh `BUILD_TESTING=OFF` Release build in `/tmp/cudmgkrnl-pass02-before-prod` succeeded. The existing E2E target compiled and linked against the production library, establishing the starting public API consumer path.

After the moves, corresponding fresh builds were run in `/tmp/cudmgkrnl-pass02-after-debug`, `/tmp/cudmgkrnl-pass02-after-release`, and `/tmp/cudmgkrnl-pass02-after-prod`. Debug and Release each built successfully; CTest passed 4/4 in both, 0 failed, 0 skipped. On the after-Debug binary, E2E `--list` succeeded with the same scenario output; smoke passed 2/2, correctness 5/5, and integration 10/10. The fresh `BUILD_TESTING=OFF` Release build succeeded.

Additional checks:

- A separate C++20 consumer including only `<cudmgkrnl/runtime.hpp>` compiled and linked against the after-production static library: pass.
- `ctest -N` registrations matched before and after after removing the build-directory banner line; all four CTest names and order are unchanged.
- `src/cuda/persistent_dispatcher.hpp` hash matched its pre-move Git blob exactly.
- `nm -C` on the production archive found `launch_add_kernel` and no probe or test-hook symbols. The test archive contains the probe, `launch_probe_kernel`, and fault-hook symbols.
- `git diff --check` and a trailing-whitespace scan pass.
- No tests were skipped. No Release E2E correctness/integration profile, performance suite, stress/soak profile, or hardware-fault reproduction was requested or run.

The build/test commands used for the after state were:

```sh
PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-after-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-after-debug
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass02-after-debug --output-on-failure
/tmp/cudmgkrnl-pass02-after-debug/cudmgkrnl_e2e --list
/tmp/cudmgkrnl-pass02-after-debug/cudmgkrnl_e2e --suite smoke
/tmp/cudmgkrnl-pass02-after-debug/cudmgkrnl_e2e --suite correctness
/tmp/cudmgkrnl-pass02-after-debug/cudmgkrnl_e2e --suite integration

PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-after-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-after-release
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass02-after-release --output-on-failure

PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-after-prod -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-after-prod
```

The before-state commands were:

```sh
PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-before-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-before-debug
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass02-before-debug --output-on-failure
/tmp/cudmgkrnl-pass02-before-debug/cudmgkrnl_e2e --list
/tmp/cudmgkrnl-pass02-before-debug/cudmgkrnl_e2e --suite smoke
/tmp/cudmgkrnl-pass02-before-debug/cudmgkrnl_e2e --suite correctness
/tmp/cudmgkrnl-pass02-before-debug/cudmgkrnl_e2e --suite integration

PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-before-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-before-release
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass02-before-release --output-on-failure

PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass02-before-prod -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-before-prod
```

The production archive inspection command was
`/usr/bin/nm -C /tmp/cudmgkrnl-pass02-after-prod/libcudmgkrnl_runtime.a`; before-state inspection
used the analogous `before-prod` archive. The before archive contained the probe wrapper (and the
AddFloat launcher), while the after archive contains only the AddFloat launcher from the probe/
kernel TU. The test archive was inspected with
`/usr/bin/nm -C /tmp/cudmgkrnl-pass02-after-debug/libcudmgkrnl_runtime_test.a`.

The standalone consumer was created outside the checkout with a source that includes
`<cudmgkrnl/runtime.hpp>`, constructs `Runtime`, and calls `is_running()`. Its imported target points
at the after-production archive and declares `cxx_std_20`; it passed:

```sh
PATH=/usr/bin:$PATH /usr/bin/cmake -S /tmp/cudmgkrnl-pass02-public-consumer -B /tmp/cudmgkrnl-pass02-public-consumer-build -G Ninja
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass02-public-consumer-build
```

The first attempt to compare CTest output included different `Test project ...` directory banners;
after dropping that first line, `diff -u` reported identical test names/order. The first unqualified
`ctest -N` attempt resolved to the broken Python wrapper; the actual comparison used
`PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir <build-dir> -N`. `git diff HEAD --check` and
`rg -n '[[:blank:]]+$'` over changed tracked and new source/document paths completed with no output.

Corrected validation-command setup issues (not product failures): an unqualified `ctest` resolved to a broken Python wrapper (`ModuleNotFoundError: cmake`), so checks used `/usr/bin/ctest` with `/usr/bin` first on `PATH`. A first CTest-list diff included different temporary build-directory banners; comparing the test listing after that banner showed identical registrations. A first temporary consumer configure pointed CMake at `/tmp` instead of its project directory, then the corrected project configured and compiled/linked successfully. A first consumer compile omitted the C++20 compile feature, then passed after declaring `cxx_std_20` as required by the public header.

### PASS 02 completion and remaining boundaries

PASS 02 is complete: repository paths now distinguish public Runtime API, runtime coordination, memory ownership, CUDA mechanisms, test-only code, standalone smoke example, and host/GPU tests. Target behavior, public Runtime methods, active-epoch submission behavior, ring protocol, synchronization, memory ownership, recovery, and test/scenario registration remain intact.

PASS 03 should begin by reviewing `Runtime::Impl` state/mutex ownership and selecting one invariant family for any extraction. It may decompose methods/data behind narrow private operations, but must keep admission, epoch transition authority, stream/pool lifetime, submission-to-buffer pin coordination, and uncertainty recovery owned by the Runtime coordinator. Investigate the allocation-readiness synchronization failure noted in PASS 01 separately before extracting allocation slot state. Do not add an allocation registry or epoch controller by default.
