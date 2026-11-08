# Kernel API implementation plan

This plan begins after the reconnaissance documented in [architecture](architecture.md) and
[feasibility](feasibility.md). Each pass has one reviewable boundary. Existing built-in kernels and
Runtime lifecycle remain the baseline; no pass replaces their implementations as a prerequisite for
the new API.

PASS 02 established ordinary execution with a temporary maximum of three buffer bindings. PASS 03
generalized the submission record and ordinary API to eight bindings. PASS 04 qualified indirect
device-function dispatch in isolation. PASS 05 integrates the same Independent body into production
resident submissions while retaining one Runtime lifecycle. See [PASS 02 results](pass02-results.md),
[PASS 03 results](pass03-results.md), [PASS 04 results](pass04-results.md), and
[PASS 05 results](pass05-results.md).

## Pass 02 — typed registration and first ordinary kernel

**Objective.** Prove the smallest complete developer-authored path: one `.cu` client defines an
Independent body, binds Runtime-owned buffers and scalars, submits through `Runtime`, and receives
ordinary stream completion through the existing `SubmissionHandle`/`wait()` protocol.

**Boundary.** Add the public compile-time kernel descriptor, typed host binding types and ordinary
launch thunk. Add a private type-erased bridge that enters the existing Runtime admission path. Do
not alter persistent command execution in this pass.

**Expected code areas.** `include/cudmgkrnl/kernel.hpp` for the public body descriptor, typed
bindings and generated ordinary adapter; `include/cudmgkrnl/runtime.hpp` for the templated submit
declaration; `src/runtime/runtime.cpp` for the private bridge, handle resolution,
size/access/alias validation and pinning; a new `.cu` client test and its CMake/CTest registration.
Add a small public E2E scenario only after the direct GPU test passes.

**Invariants.** Runtime alone owns the stream and resolves BufferHandles. This bootstrap pass accepts
at most three bound buffers to fit the current submission reference record; Pass 03 raises that
bounded limit to the proposed eight without changing the public body model. Reject foreign, stale,
released, undersized or wrongly typed bindings before launch. Pin every distinct bound allocation
before enqueue and retain pins after launch errors or uncertain completion as required by existing
failure handling. Bound arguments to 128 bytes/16-byte alignment. Preserve ordinary built-in
command behavior and epoch submission rules.

**Tests and qualification.** Compile-time positive and negative checks for body signature,
unsupported argument types, the three-buffer bootstrap limit and pack size. Host contract cases for invalid handles, buffer extents,
alias/access policy, queue exhaustion and submission ownership. GPU oracle test with irregular sizes,
non-default scalar arguments, independent index coverage, ordinary completion, release rejection
while in flight, and a second kernel after first completion. Run the focused test under Memcheck and
Racecheck. Keep it on the existing serialized CUDA resource lock.

**Completion conditions.** A standalone developer `.cu` translation unit builds against the public
headers, runs a new computation through `Runtime::submit` without edits to built-in enums/switches,
and verifies output and lifetime rejection. Ordinary built-ins and their existing tests are
unchanged and pass the same focused build/test lane. No resident capability is claimed.

## PASS 03 — generalize bounded submission references and argument metadata

**Objective.** Make Runtime's submission metadata represent typed binding lists without adding a
second lifecycle authority or an unbounded host framework. **Outcome:** implemented for ordinary
registered kernels; see [PASS 03 results](pass03-results.md).

**Boundary.** Raise the bootstrap binding limit from three to eight by widening the existing inline
record array. Keep reference lifetime with Runtime and do not modify the persistent command ABI.
Ordinary argument tuples remain distinct from future resident command payloads.

**Expected code areas.** `src/execution/submission_records.hpp`, ordinary Runtime reference
acquisition in `src/runtime/runtime.cpp`, `include/cudmgkrnl/kernel.hpp`, the public `.cu` API test,
host record-shape and lifecycle tests, and this documentation.

**Invariants.** One submission record is still the identity and lifetime record. Deduplicate repeated
handles before incrementing/decrementing in-flight counts. Allocation generations, bounded record
reuse, queue capacity, epoch generation, terminal states and recovery behavior remain unchanged.
No user data outlives its documented call or ring-slot lifetime; ordinary CUDA parameter data is
copied at launch, and any persistent payload will be copied before ticket publication.

**Tests and qualification.** Host tests for an empty record, inline capacity and record reuse; compile
checks for nine logical bindings; GPU tests for five and eight distinct allocations, repeated read
handles, rejected write aliasing, invalid-eighth-binding rollback, capacity and record reuse. Run
existing host lifecycle and focused ordinary API suites; report sanitizer and regression scope
exactly.

**Completion conditions.** All accepted binding lists are bounded and all distinct handles have
exactly one held reference from admission through confirmed completion. Existing API behavior and
record generation semantics remain unchanged. No function-pointer resident dispatch is added here.

**PASS 03 actual outcome.** The array and API limit are eight. Logical count is checked before
deduplication; record references contain distinct handles. All user-binding validation and
counter-overflow checks precede pin acquisition. Queue insertion rollback calls the existing
Runtime-owned record release routine. Generic resident dispatch, zero-buffer developer kernels and
fault-injected allocator-counter overflow remain deferred or unsupported.

## PASS 04 — qualify device entrypoint registration and CUDA device linking

**Outcome.** Qualified the isolated feasibility target on CUDA 13.4.92 / RTX 3070 (sm_86), including
separate client and dispatcher CUDA archives, device pointer acquisition/transport, indirect calls,
cooperative CTA synchronization, ring reuse and Memcheck/Racecheck/Synccheck. See
[PASS 04 results](pass04-results.md). Production Runtime targets and submission semantics remain
unchanged. PASS 05 may begin the production adapter using the proven target topology, while retaining
all Runtime admission, pinning, completion and recovery authority.

**Objective.** Complete the missing feasibility proof for a developer `__device__` entrypoint called
indirectly from the actual persistent dispatcher and its mapped command ring.

**Boundary.** Use an isolated test target first. Prove entrypoint pointer acquisition, transfer into a
command payload, indirect invocation from a cooperative dispatcher, and final link of the static
Runtime library with a separate client `.cu` body. Only after success, make the smallest CMake/device
link property changes necessary. Do not add production Runtime submissions yet.

**Expected code areas.** A new isolated experiment under `tests/kernel_api/` (not a production code
path), `CMakeLists.txt`/target properties for separable CUDA compilation and deferred/final device
link, and build notes in `docs/kernel-api/feasibility.md`.

**Invariants.** Existing production target behavior, built-in command ABI, dispatcher ticket
protocol, occupancy check, grid barriers and recovery remain unchanged during the experiment. No
host function pointer is mistaken for a device function pointer. A failed/uncertain probe is a
failed qualification, and no command is acknowledged as completed unless the actual device entry
ran and the dispatcher publishes its ticket.

**Tests and qualification.** Build separate runtime-dispatcher and client-body CUDA translation
units with the intended CMake static-library topology and architecture list. Use at least two
registered bodies with different argument packs; publish their device entrypoints through a mapped
command record and compare results against host oracles. Check final device link, executable load,
cooperative launch occupancy and function pointer validity. Run Compute Sanitizer Memcheck,
Racecheck and Synccheck on the focused isolated cases. Record toolchain, GPU and exact commands.

**Completion conditions.** A clean build from separate translation units and the static Runtime
archive successfully calls each device entry through the mapped command protocol on the selected
GPU, and sanitizer runs report no new hazards. If any condition fails, update the feasibility report
with the exact blocker and choose a constrained alternative before modifying production dispatch.

## Pass 05 — resident Runtime adapter for Independent bodies

**Outcome.** Implemented. Runtime registration resolves the generated device entrypoint before
epoch activation; active-epoch submit resolves handles, validates all bindings, packs device pointers
and scalars, acquires unique allocation references, then release-publishes the generic command into
the existing ring. The production dispatcher invokes it in its existing Independent loop and uses
the unchanged ticket completion and retirement barriers. See [PASS 05 results](pass05-results.md).

**Objective.** Submit the same compile-time body used by ordinary execution through the existing
active epoch and bounded cooperative command ring.

**Boundary.** Add one `RegisteredIndependent` command member and dispatch branch. Preserve built-in
operation members and SumFloat's explicit collective branch. Thread validated argument data through
the existing Runtime admission and completion records.

**Expected code areas.** `src/cuda/persistent_dispatcher.hpp/.cu`, generated device-callable adapter
header near `include/cudmgkrnl/mapping/`, Runtime submission/command construction in
`src/runtime/runtime.cpp`, CMake device-link properties proven in Pass 04, and focused dispatcher
tests under `tests/`.

**Invariants.** One dispatcher and one Runtime lifecycle; one ring ticket per submission; command
payload is fully written before release publication; no slot reuse before completion; each unique
buffer stays pinned until completion is observed; CTA geometry passes existing cooperative
occupancy validation; all CTAs preserve ticket selection, work completion and exit rendezvous;
unknown entry and unresolved completion never become success.

**Tests and qualification.** Compare the same new computation's ordinary and resident results over
irregular sizes, multiple CTAs and repeated tickets. Test empty/idle transitions, ring-slot reuse,
foreign/stale/undersized handles, in-flight release rejection, active epoch submission, drain,
shutdown, and injected wait/drain recovery around real pending work. Run focused Racecheck,
Memcheck and Synccheck and bounded repeated dispatcher runs. Confirm the existing built-in and
SumFloat tests remain intact.

**Completion conditions.** One public submission can use the same body in both Runtime modes and
produce oracle-equal results. Ticket counts, completion counts and allocation pins settle exactly
once under tested success and recovery paths. No per-kernel central enum or union arm is required.

## Pass 06 — public contract and regression qualification

**Objective.** Finalize the first supported kernel class as a stable public contract with examples,
diagnostics and regression evidence.

**Boundary.** Public docs, examples, validation messages and focused E2E/sanitizer coverage only.
Do not add Block scope, collectives, PTX loading, generic shared memory or plugin discovery.

**Expected code areas.** `docs/kernel-api/architecture.md`, `docs/kernel-api/feasibility.md`,
`docs/kernel-api/implementation-plan.md`, `docs/testing.md`, a small public example under
`examples/`, and the registered-kernel E2E/test sources.

**Invariants.** Document only tested toolchains and hardware; keep CUDA errors distinct from
completion; preserve API ownership checks, bounded work/argument limits, epoch retirement and
failure retention. Tests that time out are not evidence of GPU completion.

**Tests and qualification.** Build production and test libraries with supported architectures. Run
host contract tests, focused registered-kernel ordinary/resident tests, selected E2E smoke and
integration scenarios, and the relevant sanitizer profiles. Record passed, failed, skipped and
unrun checks separately and include exact toolchain/device context.

**Completion conditions.** The example builds solely against public headers, both execution modes
are covered by repeatable oracle tests, sanitizer results are attached to the supported contract,
and all unsupported synchronization/features are explicit in public docs. A wider performance claim
requires separately designed measurements and is not a completion condition for the API.

**PASS 06 actual outcome.** Implemented and qualified for the documented NVCC/CMake/GPU configuration.
The project installs and exports `cudmgkrnl::runtime`; the separate example project consumes that
package, final-links client device code, and passes ordinary and resident CPU oracles. The root
build also includes the example as a serialized CTest target with focused sanitizer profiles. See
[PASS 06 results](pass06-results.md) for the exact build, test and sanitizer matrix.

## Pass 07 — sustained execution and reliability qualification

**Objective.** Exercise the existing public ordinary and resident APIs through repeated submission,
ring reuse, mixed built-in/generic work, allocation churn and sequential epochs with deterministic
host oracles.

**Boundary.** Add one standalone CUDA stress client under `tests/kernel_api/stress/`, bounded CTest
profiles and reporting/documentation. Normal workload execution must use only public Runtime APIs;
fault injection remains in the existing isolated test targets. No Runtime execution algorithm,
scheduler, queue, allocator or kernel contract changes are in scope.

**Expected code areas.** `tests/kernel_api/stress/`, root CMake test registration, README/testing
guides and PASS 07 Kernel API documentation.

**Invariants.** Preserve the existing 1024 maximum active submission/ring capacity, record and epoch
generations, unique-allocation pinning, ticket publication/completion order, and unresolved-work
recovery. Wait for accepted commands and drain each epoch; a timeout is failure and never evidence
that the GPU has stopped using a buffer.

**Tests and qualification.** Fast CTest must remain bounded while crossing a ring wrap and exercising
ordinary/resident developer bodies, built-ins, ownership rejection and multiple epochs. The opt-in
extended run targets 10,000 or more ordinary and resident custom submissions and 1,000 epochs.
Compute Sanitizer Memcheck, Racecheck and Synccheck cover the fast mixed workload. Debug/Release full
CTest and an optional duration-controlled soak are recorded separately.

**Completion conditions.** Record actual workload counts, build/runtime/device versions, failures,
resource peaks, exact CTest/sanitizer outcomes and any skipped reliability boundary. Soak qualification
is separate and may only be claimed for an actually executed duration-controlled run.

**PASS 07 actual outcome.** The bounded stress client and fast, opt-in extended and opt-in soak CTest
profiles are implemented. Extended Debug stress has completed 12,000 ordinary developer submissions,
12,999 resident developer submissions and 1,001 epochs with passing oracles. Final Debug/Release
suite and soak qualification are recorded in [PASS 07 results](pass07-results.md).

## Pass 08 — controlled performance characterization

**Objective.** Compare the existing ordinary launch and cooperative resident paths using the same
public Independent bodies. Measure host admission, host-observed completion, sustained throughput,
and resident activation/drain independently.

**Boundary.** Add `benchmarks/kernel_api/` and performance methodology/results only. Preserve
production scheduling, protocol, lifecycle, memory ownership and API behavior. Device-only
per-command time is unavailable unless valid instrumentation is independently justified.

**Workloads.** Fixed tiny through large and irregular geometries; minimal compute, dependent
arithmetic, read/write traffic, five-buffer and eight-buffer bodies. Repeated warm runs vary bounded
submission depth and resident CTA count. Validate outputs outside timed regions.

**Qualification.** Run clean Debug and Release configured CTest suites, Release benchmark sweeps,
and focused sanitizers for any new CUDA behavior. Label host intervals as host measurements and
capture GPU/toolchain context and variation. Do not infer device bandwidth or individual resident
command duration from host timing.

**PASS 08 actual outcome.** The benchmark harness and methodology are implemented. On the documented
RTX 3070, the measured Release matrix showed lower resident admission time but higher host-observed
completion latency and lower confirmed throughput for every compared case. Four cooperative CTAs
improved large resident cases without reversing that result. Clean Debug and Release CTest passed;
focused benchmark Memcheck, Racecheck and Synccheck passed. See [PASS 08 results](pass08-results.md)
and the machine-readable records in `performance/`.

**PASS 09 actual outcome.** An opt-in diagnostic dispatcher build adds bounded per-ticket
device-globaltimer records without changing the normal target. The source inventory confirms
system-scope release/acquire publication and completion, three cooperative grid synchronization
points per command, and host polling/sleep. On the RTX 3070 the standalone 1,000-iteration probe
measured about 686–695 ns per grid barrier versus 18.4 ns per CTA barrier, subject to 1.024 us
timer quantization. Host observation for tiny depth-1 resident commands clustered around the
configured 50 us sleep and scheduler delay. Diagnostic instrumentation materially perturbed some
workloads, so its device stage times are coarse attribution evidence only. The report does not
attribute the complete ordinary/resident gap to a single cause and leaves optimization readiness
unqualified. See [PASS 09 results](pass09-results.md) and [diagnostic methodology](diagnostics/timing-methodology.md).
