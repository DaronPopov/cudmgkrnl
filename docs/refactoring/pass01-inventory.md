# PASS 01 — Repository architecture inventory

## Inspection record

- Repository: `DaronPopov/cudmgkrnl` (checkout `/home/daron/cudmgkrnl`)
- Branch: `main`
- Inspected commit: `b0bfd7dea9d2937b24eb92374f6f1034b4e34c60`
- Working tree before this document: clean (`git status --porcelain=v1` empty)
- Tracked tree: 25 paths listed below. Build products are not tracked.
- Tool/hardware observation: `/usr/bin/cmake`, Ninja, CTest, and `/usr/local/cuda-13.4/bin/nvcc` are available; CUDA Toolkit 12.6, 13.1, 13.3, and 13.4 directories are present, and `nvidia-smi` reports an NVIDIA GeForce RTX 3070 (compute capability 8.6).

All statements below describe the inspected revision. Recommendations are clearly identified as proposed. LOC/byte counts are from `wc -lc` over tracked files at this revision.

## Current tracked tree

```text
.clang-format
.gitignore
CMakeLists.txt
CMakePresets.json
README.md
docs/architecture.md
docs/testing.md
include/cudmgkrnl/memory/device_allocation.hpp
include/cudmgkrnl/runtime.hpp
include/cudmgkrnl/smoke.hpp
src/cuda/smoke.cu
src/main.cpp
src/memory/device_allocation.cpp
src/persistent_dispatcher.cu
src/persistent_dispatcher.hpp
src/runtime.cpp
src/runtime_probe.cu
src/runtime_probe.hpp
src/runtime_test_hooks.cpp
src/runtime_test_hooks.hpp
tests/CMakeLists.txt
tests/e2e/harness.hpp
tests/e2e/main.cpp
tests/e2e/report.cpp
tests/e2e/scenarios.cpp
tests/runtime_gpu_tests.cpp
tests/runtime_host_tests.cpp
```

## File inventory

Visibility: **public** means installed-style consumer include/API exposure in `include/`; **private** means implementation, executable, test, or documentation source. “Destination” is the proposed path after the full migration, not a change made in PASS 01. Risk estimates apply to moving/extracting while preserving behavior.

| Current path | Type; LOC / bytes | Responsibility and main declarations | Dependencies / CUDA / test coupling | Domain → proposed destination | Move / extract; risk |
|---|---:|---|---|---|---|
| `.clang-format` | config; 8 / 175 | Formatting policy | None | Build infrastructure → retain | No / no; low |
| `.gitignore` | config; 22 / 214 | Ignore build/report artifacts | None | Build infrastructure → retain | No / no; low |
| `CMakeLists.txt` | CMake; 77 / 3,515 | Project, C++/CUDA standards, CUDA architecture, production/test libraries and executables | Directly enumerates runtime CUDA units; duplicates runtime sources into test variant | Build infrastructure → retain at root | No relocation; edit only in PASS 02/03; high due target/source membership |
| `CMakePresets.json` | JSON; 38 / 995 | Debug/Release Ninja presets, architecture 86 | CMake | Build infrastructure → retain | No; low |
| `README.md` | Markdown; 74 / 3,499 | Project scope, requirements, build/test entry points | References architecture/testing docs | Documentation → retain | No; low |
| `docs/architecture.md` | Markdown; 417 / 31,687 | EBU ownership/lifecycle design, constraints, pass history and implementation decisions | Source names and verification claims; consult when behavior changes | Documentation → retain; cross-link contracts/refactoring | No; review in later docs pass; medium |
| `docs/testing.md` | Markdown; 205 / 11,812 | Test layers, suite CLI, resource bounds, report format and invocation | CMake target names and current scenario inventory | Documentation → retain | No; later organization update; low |
| `include/cudmgkrnl/runtime.hpp` | C++ header; 206 / 7,134 | Public `Runtime`, config/stats, workload, opaque buffer/submission/epoch handles and states; also declares private `detail` probe and test hook seams | Standard library only in production; `CUDMGKRNL_TESTING` adds chrono and test declarations. Friend declarations couple private seams to public class definition | Public API → retain as canonical umbrella header | No split now; remove testing seam from public surface only with controlled compatibility/target design; medium |
| `include/cudmgkrnl/memory/device_allocation.hpp` | C++/CUDA header; 43 / 1,534 | `memory::DeviceAllocation`, stream-ordered pool allocation RAII and internal raw pointer access | Includes `cuda_runtime_api.h`; friends `Runtime` and probe; not used by consumers in documented API | Resource/allocation management → `src/memory/device_allocation.hpp` | Relocate; no extraction beyond current class; low-medium (include path/source private include update) |
| `include/cudmgkrnl/smoke.hpp` | C++ header; 5 / 102 | `add_one` standalone smoke kernel function declaration | No CUDA header in signature; smoke executable only | Build/demo support → `src/cuda/smoke.hpp` or `examples/smoke/` private header | Move from public include; small compatibility question, low |
| `src/cuda/smoke.cu` | CUDA; 20 / 587 | `add_one_kernel` and `add_one` demo kernel | CUDA Runtime; `smoke.hpp` | Build/demo support → `examples/smoke/add_one.cu` (or retain `src/cuda/smoke.cu` if examples are intentionally not introduced) | Relocate coherently with `main.cpp`; low |
| `src/main.cpp` | C++; 85 / 2,845 | Standalone device discovery, host vectors, allocation/copy/sync/numerical smoke program | CUDA Runtime, `add_one`; separate from `Runtime` | Build/demo support → `examples/smoke/main.cpp` | Relocate; low |
| `src/memory/device_allocation.cpp` | C++; 82 / 2,975 | CUDA pool allocation, enqueue-free, confirmed free completion and conservative destructor fallback for `DeviceAllocation` | Private allocation header, CUDA Runtime, exception formatting | Resource/allocation management → `src/memory/device_allocation.cpp` | Path stays but header moves; no extraction; low |
| `src/persistent_dispatcher.cu` | CUDA; 90 / 3,418 | One-block persistent kernel, system-scope ring atomics, ticket consumption, stop/recheck and test hold handshakes; exports `launch_persistent_dispatcher` | `persistent_dispatcher.hpp`, CUDA atomics/runtime; writes only ring protocol state and output | CUDA execution + persistent transport mechanism → `src/cuda/persistent_dispatcher.cu` | Relocate with private protocol header; no semantic extraction; medium due device compilation and ordering |
| `src/persistent_dispatcher.hpp` | C++ header; 35 / 1,009 | Ring capacity, command/ring layout, launch declaration; conditional test fields | CUDA-free but shared host/device ABI contract; test macro changes layout | Persistent command transport → `src/cuda/persistent_dispatcher.hpp` | Relocate; preserve exact shared layout and compile definitions; medium |
| `src/runtime.cpp` | C++/CUDA host; 1,120 / 53,928 | `Runtime::Impl`; device/runtime lifecycle; memory slots/accounting; submit records/admission; ordinary launches; persistent ring lifecycle/recovery; epoch state/history; synchronization, cleanup, private probe and test friends | Public runtime and allocation headers, probe/dispatcher/test headers, CUDA Runtime + cuda atomics; includes all state domains in one TU and one mutex | Runtime coordination retained in `src/runtime/runtime.cpp`; private definition to `src/runtime/runtime_impl.hpp`; extraction into `src/memory/` and `src/execution/` only where stable internal APIs can be justified | Must extract selectively after physical move; high. Preserve one lifecycle authority and mutex serialization |
| `src/runtime_probe.cu` | CUDA; 36 / 1,332 | `add_one_kernel`, `add_float_kernel`, launch wrappers for runtime probe and ordinary AddFloat | CUDA Runtime; launcher declarations are in runtime.cpp, probe wrapper in runtime_probe.hpp | CUDA execution → `src/cuda/kernels.cu` (probe launch wrapper may remain test-only CUDA source) | Relocate and clarify production/test membership; medium |
| `src/runtime_probe.hpp` | C++ header; 12 / 279 | `detail::launch_runtime_buffer_probe(Runtime&, BufferHandle, BufferHandle, size_t)` | Includes full public runtime header; grants friend path into `Runtime::Impl`; only GPU test calls it | Internal testing/fault injection or `src/testing/runtime_probe.hpp` | Relocate; likely make probe declaration/source test-only in PASS 02 once CMake is updated; medium |
| `src/runtime_test_hooks.cpp` | C++; 63 / 1,691 | Test-only global fault flags, gates, points, contention counter and synchronization | Header only; test compilation macro; linked only to test runtime target | Internal testing → `src/testing/runtime_test_hooks.cpp` | Relocate; no extraction; low |
| `src/runtime_test_hooks.hpp` | C++ header; 43 / 1,472 | `Fault`, `Point`, `Gate`, arm/consume/checkpoint and probe APIs | Standard library only; included in runtime.cpp and GPU test | Internal testing → `src/testing/runtime_test_hooks.hpp` | Relocate; no extraction; low |
| `tests/CMakeLists.txt` | CMake; 7 / 455 | Registers smoke, host, and GPU tests; GPU serialization/skip code 77 | Parent target definitions and resource lock | Build infrastructure → retain at `tests/CMakeLists.txt` | No; low |
| `tests/e2e/harness.hpp` | C++ header; 73 / 1,760 | `Config`, `GpuInfo`, scenario/result/measurement records and harness function declarations | Public runtime header plus STL; private to E2E | Public E2E → `tests/e2e/support/harness.hpp` (or `tests/e2e/harness.hpp`; keep shared contract obvious) | Optional move only; low |
| `tests/e2e/main.cpp` | C++; 183 / 7,316 | CLI parsing, GPU metadata query, suite selection, fail-fast scenario execution and report dispatch | Harness, CUDA runtime for metadata, report/scenario functions | Public E2E → `tests/e2e/main.cpp` | No needed split; low |
| `tests/e2e/report.cpp` | C++; 185 / 7,338 | Statistical summary, JSON/CSV escaping/serialization, atomic file write | Harness, filesystem/streams; no CUDA | Public E2E → `tests/e2e/report.cpp` | No; cohesive; low |
| `tests/e2e/scenarios.cpp` | C++; 940 / 42,339 | CPU oracle/fixtures; lifecycle, allocation, submissions, epochs, invalid API, seeded state model, performance scenarios and registration | Public API only; shared local helpers; CUDA is indirect via Runtime | Public E2E → split into domain-focused scenario translation units and support helpers | Split; medium, test registration must remain stable |
| `tests/runtime_gpu_tests.cpp` | C++; 1,076 / 53,531 | GPU lifecycle, faults, transfer recovery, host interleavings, dispatcher handshakes, epoch identity/replacement, stress, allocation/numerical paths | Public runtime + private probe/hooks + CUDA runtime; test-only runtime library | GPU/fault tests → `tests/gpu/` and `tests/faults/` files | Split by invariant families; medium-high due shared fixture/hook logic and CMake linkage |
| `tests/runtime_host_tests.cpp` | C++; 77 / 2,828 | Host-available construction, pre-start validation, capacity/config, stop/restart contract | Public API only, no CUDA direct calls | Host tests → `tests/host/runtime_contract_tests.cpp` | Rename/move only; low |

All current public declarations reside in `runtime.hpp` except `add_one` in `smoke.hpp`. `DeviceAllocation` is under the public include root physically, but it is explicitly documented “Runtime-only,” exposes CUDA types and has no consumer role. It is a physical organization issue, not evidence for adding a public memory API.

## Responsibility concentrations and structure

### `Runtime::Impl` is the authority boundary, not just a large implementation

`Runtime::Impl` in `src/runtime.cpp:92-213` owns the runtime identity, CUDA stream/pool, admission flags, transfer uncertainty, allocation slots/accounting, submission records/queue, epoch records/generation/history, mutex, mapped ring pointers, command counters and launch count. Methods in this same type settle references, reap allocation slots, observe persistent completion, derive dispatcher state, and recover/drain the dispatcher (`runtime.cpp:120-352`). Public methods below it mutate the same state under `impl_->mutex`.

This is strong semantic centralization but excessive physical concentration. Splitting the source into independent owners without an explicit coordination contract would create multiple lifecycle authorities or expose mutable state. `Runtime::Impl` should remain the single transaction coordinator. Candidate private helpers may own narrow data representation and operations, but `Runtime` alone must decide admission/retirement and order state transitions.

### Oversized tests are real responsibility accumulations

- `runtime_gpu_tests.cpp` combines transfer uncertainty, dispatcher fault recovery, concurrency/interleaving gates, repeated activation/drain, epoch replacement/identity, allocation accounting and numerical checks. Its test-only dependency on `runtime_probe.hpp`, `runtime_test_hooks.hpp`, and `cudmgkrnl_runtime_test` is deliberate and separate from production.
- `e2e/scenarios.cpp` combines public scenario setup, CPU oracle, seeded operation model, performance measurement, and scenario registry. It remains production-API-only and should split on scenario/helper cohesion, not line count.
- `docs/architecture.md` is a historical architecture/decision record (417 lines), not runtime code. It is not a source modularity defect; later docs should link a concise current contract page and keep pass histories clearly dated.

### Misleading or inconsistent locations

1. `include/cudmgkrnl/memory/device_allocation.hpp` is an internal CUDA owner exported through the public include root. Move it to `src/memory/`.
2. CUDA implementation placement is split: smoke lives under `src/cuda/`; the runtime probe and persistent dispatcher live at `src/`. Place runtime CUDA units and the shared ring protocol under `src/cuda/` consistently. The smoke demo can become `examples/smoke/` or remain a clearly separate CUDA sample.
3. `src/runtime_probe.{hpp,.cu}` is test-only in observed use, yet the production runtime library compiles the `.cu` and `runtime.hpp` publishes its friend seam. Keep it out of production if its only use remains test injection; do not remove it before confirming no consumer/production symbol dependency.
4. `src/main.cpp` is a demo executable, not runtime coordination; move to `examples/` with the smoke kernel.
5. `runtime.hpp` contains test-only hook declarations/friends under a compile definition. This is conditionally absent for normal consumers, but it expands the public header's source-level responsibilities and requires consistent macro compilation across the test runtime and test executable.

## Actual dependency and state facts

- `runtime.hpp` is CUDA-header-free in production. The public handle fields are private; `BufferHandle` carries slot, generation, runtime owner; `SubmissionHandle` adds epoch generation; `EpochHandle` carries generation and owner. Only `Runtime` and explicit detail friends can construct/read identity components (`runtime.hpp:54-113`).
- `DeviceAllocation` owns one pointer plus device, pool, stream, size and free-enqueued state. Its destructor enqueues/free-synchronizes conservatively; `complete_free()` clears the owner only after caller confirmation (`device_allocation.cpp:18-82`). Runtime slot generation and logical accounting remain in `Runtime::Impl`.
- `submit_impl()` validates descriptor shape, authority, handles, aliases, bounds and references; reserves a bounded submission record; pins each buffer; then either writes/publishes the mapped ring command or launches ordinary AddFloat (`runtime.cpp:584-704`). This is a semantic transaction across submission, allocation and epoch state.
- Persistent ring host state is allocated/mapped/freed and assigned to the current epoch by `Runtime::Impl`. Device code reads published/stop, copies a ticketed command, writes output, and stores completed/kernel-state atomics (`persistent_dispatcher.cu:13-87`). Host synchronization—not a timeout or query failure—confirms safe reclamation (`runtime.cpp:250-352`, `975-1028`).
- All mutating Runtime entry points serialize through one `Impl::mutex`; long stream synchronization and dispatcher polling occur while it is held. `is_running()` reads a separate atomic admission flag. Moving waits outside the lock would require a proven reservation/fencing protocol and is not a structural-only change.
- `epoch_status()` reads stored host-side epoch counters and the outstanding queue without calling `observe_persistent()` (`runtime.cpp:893-911`). `status()` and `dispatcher_stats()` call `observe_persistent()` first (`706-717`, `942-957`). Thus epoch completion fields are an observation snapshot, not a refreshed CUDA poll.
- Completed persistent submission records are observed via ring completion and removed from queue; ordinary queue/reference settlement occurs on wait/synchronize/shutdown. Record reuse is bounded by configured `submission_capacity`; a terminal record is reusable only after references are released (`runtime.cpp:648-660`).
- CMake makes `cudmgkrnl_runtime` the production static library. `cudmgkrnl_runtime_test` recompiles runtime and CUDA files with `CUDMGKRNL_TESTING` and adds hooks. GPU tests see `src/` private headers; E2E links only production runtime (`CMakeLists.txt:32-71`). This is the correct public-API/fault-injection separation to preserve.

## Public/private surface and contract review

### Public API surface

`include/cudmgkrnl/runtime.hpp` exposes `ArenaConfig`, `RuntimeConfig`, `ArenaStats`, opaque handles, access/workload enums and descriptor, epoch/submission/dispatcher states and snapshots, and noncopyable/nonmovable `Runtime`. It exposes no raw device pointer, stream, ring, slot index, queue or custom scheduler interface. `smoke.hpp` is a separate sample entry point and should not be mistaken for a Runtime facility.

### Contract classifications

| Finding | Classification | Evidence / disposition |
|---|---|---|
| Runtime/source and public/private header locations do not reflect visibility | Physical organization issue | DeviceAllocation under `include`; CUDA runtime sources scattered; smoke program under `src`. Move only, preserve symbols/behavior. |
| One 1,120-line Runtime TU contains several cohesive but interdependent state families | Internal modularity issue | `Runtime::Impl` and all entry points share one mutex and invariants. First reorganize physically; then extract narrow private helpers with a single authority. |
| Unscoped `submit(workload)` performs persistent publication during an Active epoch | Public contract choice with authority ambiguity | `submit_impl()` sets `persistent = dispatcher_state == Active` when `required_epoch == nullptr`; `docs/architecture.md:344-347` explicitly documents this as backward-compatible behavior. The explicit overload additionally validates an epoch handle, but the unscoped path is not a code/docs inconsistency. The implicit authority may be less obvious to API readers; preserve as-is through structural passes and only revisit via an explicit contract decision. |
| `epoch_status()` is cached host observation while `status()` and dispatcher stats refresh | Public contract ambiguity / documentation issue | Direct code path above. Clarify documented freshness semantics before considering implementation behavior change. |
| Long mutex-held CUDA waits serialize unrelated API callers | Performance concern / internal modularity constraint | Wait, drain, allocation/release and sync paths hold mutex while waiting. Tests explicitly assert contenders reach lock boundary. Preserve in organization-only pass; investigate only with measured need and separate correctness design. |
| Allocation readiness synchronization failure leaves slot marked `allocating`, logical bytes charged, and allocation object present | Potential correctness/recovery concern | `allocate()` mutates slot/accounting before `cudaStreamSynchronize`; no observed dedicated injected readiness-failure test. This is conservative with respect to physical ownership, but recovery/accounting semantics require focused analysis/test before changing. Not a demonstrated blocker to file movement; do not “fix” during structural work. |
| Failed allocations have internal `allocating`/`retiring` states, not public recovery state | Public contract ambiguity / potential correctness concern | No public handle is returned before allocation readiness; exact failed CUDA synchronization behavior needs targeted test/fault semantics. Retain current semantics pending separate task. |
| Test seams declared/friended from public `Runtime` header under macro | Internal modularity issue | `runtime.hpp:14-30, 185-198`; hooks compile only in test runtime. Later isolate hook access without making production ABI/API depend on tests, while preserving private test target. |
| `runtime_probe` friend can look up/pin buffers and launch test probe through Runtime internals | Internal modularity issue | `runtime_probe.hpp`, `runtime.cpp:1033-1060`; only GPU tests call it in tracked sources. Prefer test-only object/source membership after CMake confirms. |
| CUDA completion query failure and timeout are not termination proof | Potential correctness hazard already handled conservatively | Dispatcher recovery retains mapped ring on uncertain exit (`runtime.cpp:250-352`, `begin_epoch` catch); transfer guard blocks use until confirmed sync (`520-574`). Preserve exactly. |
| No separate allocation registry implementation is justified by current code | Avoided unnecessary abstraction | Slot table, generations, references and logical accounting are tightly coupled to Runtime's mutex and submissions. Do not create registry module until a stable internal boundary emerges. |
| No separate epoch-controller implementation is currently justified | Avoided unnecessary abstraction | Epoch state, ring ownership, publication counters and recovery transitions are mutually coordinated in Runtime. Policy may be documented/extracted as private helpers, not given an independent authority. |

No source-level evidence in this inspection proves a critical correctness defect that should block behavior-preserving physical reorganization. The allocation-readiness error path deserves a dedicated follow-up investigation before state extraction. This conclusion is static analysis, not fresh runtime qualification.

## Architectural strengths to preserve

1. One Runtime owns device selection, stream, pool, allocations, submission accounting, dispatcher and epochs; no global scheduler.
2. Buffer, submission and epoch identities are opaque, owner-scoped and generation-safe; stale/foreign use is rejected.
3. Physical allocation lifetime is separate from execution authority: buffers persist through sequential epoch retirement.
4. Admission and resource capacities are bounded (submission capacity max 1,024; ring uses the configured capacity capped by that bound; epoch history 64; one active epoch).
5. Buffer references pin allocations through uncertain/in-flight work; stream-ordered free is only completed/reaped after confirmation.
6. Persistent dispatch is explicit opt-in, one CUDA block, one runtime-owned mapped host ring; shutdown/drain cooperatively retires it.
7. Public E2E links production library and uses only public Runtime. Fault-injected GPU tests use a separately compiled testing runtime.
8. CUDA kernels are mechanisms; host Runtime remains the single policy and ownership authority.

## Baseline commands and observed result

Presets and test registration were inspected in `CMakePresets.json`, root `CMakeLists.txt`, and `tests/CMakeLists.txt`. The in-tree `build/debug/CMakeCache.txt` pre-existed and points to `/home/daron/persistocuda`; the preset configure correctly refused to reuse a cache generated from another source tree. That cache was left untouched. A fresh external Debug build was then configured, built and tested with:

```sh
PATH=/usr/bin:$PATH CUDACXX=/usr/local/cuda-13.4/bin/nvcc /usr/bin/cmake -S . -B /tmp/cudmgkrnl-pass01-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCUDMGKRNL_CUDA_ARCHITECTURES=86
PATH=/usr/bin:$PATH /usr/bin/cmake --build /tmp/cudmgkrnl-pass01-debug
PATH=/usr/bin:$PATH /usr/bin/ctest --test-dir /tmp/cudmgkrnl-pass01-debug --output-on-failure
```

Observed result at the inspected source revision: Debug configure succeeded with CMake 3.25-compatible system CMake, GNU 15.2.0 and NVCC 13.4.92; all 23 build steps succeeded. CTest passed 4/4 (`cudmgkrnl_e2e_smoke`, `cudmgkrnl_smoke`, `cudmgkrnl_runtime_host`, `cudmgkrnl_runtime_gpu`), with 0 failed and 0 skipped, total 0.97 seconds. The CUDA smoke, GPU lifecycle and E2E smoke executed on the RTX 3070; this is current physical GPU evidence for those registered tests only. Release was not run. CTest registers smoke, host, GPU lifecycle and E2E smoke; CUDA tests use return code 77 as skip and a serial GPU resource lock. Historical outcomes in `docs/testing.md` remain historical and are not substituted for this result.
