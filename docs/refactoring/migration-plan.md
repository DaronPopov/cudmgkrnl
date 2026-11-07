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
- **Exact files affected:** `src/runtime/runtime.cpp`, `src/runtime/runtime_impl.hpp` if required, `src/memory/device_allocation.*`, optionally one or more small `src/execution/` private files only when justified, `CMakeLists.txt`, focused GPU/host tests only if they assert existing behavior, `docs/architecture.md`/new `docs/contracts.md` for clarified facts.
- **New paths:** likely `runtime_impl.hpp`; a `submission_records` or `allocation_slots` helper file only with concrete cohesive operations; no separate epoch-controller file absent independent contract.
- **Old paths removed:** only extracted definitions from `runtime.cpp` after replacement calls compile; `Runtime::Impl` remains coordinator.
- **Expected implementation changes:** move related methods/data representation behind private helpers. Keep device, stream, pool, admission, epoch state, lock ownership, cross-domain transition decisions in Runtime. No callbacks/virtuals/DI.
- **Public API impact:** none. Resolve or defer unscoped submit authority and epoch snapshot freshness as explicit separate contract decision; do not silently change.
- **Behavior preservation:** generation checks, error categories where documented, queue capacity, current submit overload behavior, pinned references, async uncertainty retention, epoch transitions, cleanup order unchanged.
- **Required coverage:** host and GPU contract suite; targeted fault recovery/interleavings; E2E smoke/correctness/integration; production no-test-hooks build; sanitizer/static checks only if supported and appropriate. Record GPU execution evidence separately.
- **Rollback:** extract one invariant family at a time; retain original path/revert each small commit if focused tests or review identify changed transition behavior.
- **Completion:** no module independently owns lifecycle transitions; dependency graph is acyclic; each mutable state has one writer authority; focused tests and full baseline preserve results.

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
