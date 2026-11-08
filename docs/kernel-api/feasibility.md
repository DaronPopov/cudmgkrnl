# Kernel API feasibility

## Findings

The design is an extension of the current Runtime, not a new launch service. The public Runtime
owns the stream, memory pool, opaque generation-checked buffers, bounded submission records, the
persistent command ring and epoch retirement. PASS 02 added typed ordinary kernels. PASS 05 uses
the same body through the production persistent dispatcher after explicit per-Runtime registration.
Built-in operations and the separate raw-pointer mapping experiment retain their existing paths.

The ordinary mapped and resident built-ins share `SaxpyBody` and `ClampedAffineBody` through
`mapped_operations.cuh`, but the Runtime converts typed descriptors into a `DeviceCommand`
enum/union. `AddFloatBody` is also defined there for the resident switch, while ordinary AddFloat
uses its own kernel in `kernels.cu`. The persistent kernel dispatches the union by identity, with a
separate `SumFloat` collective branch. The built-in path demonstrates some body reuse, not external
registration. The new typed ordinary path does not pass through those operation identities or
switches.

## Dispatch candidates

| Mechanism | What it means here | Assessment |
|---|---|---|
| Compile-time body + ordinary launch template | Instantiate a typed `__global__` adapter in the developer's CUDA translation unit. Runtime invokes a host launcher thunk on its own stream after admission. | Recommended for ordinary execution. Fits C++ templates, typed arguments and the existing stream lifecycle. Does not solve resident dispatch alone. |
| Compile-time central operation table/switch | Add every body to a generated template table or switch compiled into the resident kernel. | Rejected as the primary extension mechanism. A hand-maintained central table still changes for every kernel; code generation would add another registration/build system. It is acceptable only as a temporary diagnostic. |
| Device-callable function pointer | Compile a typed body wrapper as `__device__` code and have the resident kernel indirectly call it with a generic invocation pack. | Selected. Pass04 qualified pointer acquisition, transport and indirect invocation in isolation; Pass05 qualified the generic branch in the production cooperative dispatcher on CUDA 13.4.92 / sm_86. The Runtime resolves pointers before epoch activation and commands still use the production ticket/completion protocol. |
| Runtime module loading/PTX JIT | Load a separately compiled module and resolve a device entry at runtime. | Rejected for this phase. It creates module lifetime, code identity, relocation, versioning and registration questions that the current executable-local static runtime does not need. Revisit only for an explicit dynamic plugin requirement. |

### `__global__` and `__device__` boundary

The ordinary adapter may launch a developer-specific `__global__` wrapper from host code on the
Runtime-owned stream. A device function cannot launch another ordinary kernel in the existing
design, and the cooperative persistent kernel cannot call an arbitrary `__global__` entry by
changing its command tag. Its extensible call target must be device-callable code (`__device__`),
invoked by resident threads within the already-running grid. Nested launches/dynamic parallelism are
not proposed.

### Device linking requirements

The current `CMakeLists.txt` sets CUDA C++20 and explicit architecture targets (default `86`). The
production Runtime static targets use `CUDA_SEPARABLE_COMPILATION ON` and defer device symbol
resolution. A client-provided device entrypoint
indirectly called by the dispatcher crosses CUDA translation units and needs relocatable device
code plus a final device-link step that includes both the runtime and client device objects. The
build must defer device linking for the static runtime archive and resolve device symbols in the
final executable; the consumer target also needs CUDA device-link participation. Pass04 demonstrates
this topology in an isolated target: both CUDA static archives use `CUDA_SEPARABLE_COMPILATION ON`
and `CUDA_RESOLVE_DEVICE_SYMBOLS OFF`, while the final CUDA-aware executable uses separable
compilation and `CUDA_RESOLVE_DEVICE_SYMBOLS ON`, targeting configured architecture 86. Pass05
applies the same archive/final-executable topology to the production Runtime and its client tests.
Debug and Release executables both completed final device linking in clean build directories.

No assumption is made that an ordinary host function pointer is callable on the device. The resident
command field must carry a valid device function pointer value or a bounded table index whose table
contains such pointers. The probe uses a device entry pointer plus a fixed, 16-byte-aligned 128-byte
argument payload. Host code obtains entry values with `cudaMemcpyFromSymbol` from device variables
initialized to `__device__` function addresses; it never casts host function pointers. It copies the
entry into mapped ring memory, and the dispatcher records the observed bits for host comparison.
The Runtime performs `cudaMemcpyFromSymbol` during explicit registration, before launching the
persistent grid, and stores the result in a bounded 64-entry per-Runtime table associated with its
configured device. Resident submit looks up that type key and never accepts an address from the
caller. Multi-device/context association beyond one Runtime per selected device, unloading/reloading
device images, and portability to other architectures remain unqualified.

## Isolated experiment and evidence

The PASS04 feasibility probe is under `tests/kernel_api/resident_probe/`. It links the production
`cudmgkrnl_runtime` archive, a separately compiled dispatcher `.cu` archive, and a client `.cu`
archive into a CUDA-aware CXX executable. The client defines two device bodies and exports actual
device entrypoint addresses with `cudaMemcpyFromSymbol`. Both are invoked indirectly by a cooperative
multi-CTA persistent kernel after publication in mapped memory. The different packs include an
80-byte / 16-byte-aligned pack containing seven distinct input pointers, one output pointer, and two
scalars. Detailed commands and results are in [PASS 04 results](pass04-results.md). PASS04 did not
establish production adapter correctness; PASS05 tests the actual dispatcher call site. Neither
pass qualifies multi-device pointer validity or arbitrary CUDA feature support in Independent bodies.
See [PASS 05 results](pass05-results.md).

## Existing geometry and synchronization evidence

The current ordinary mapped kernel uses 128 physical threads per CTA, computes a flat physical
index and invokes at most one body call per in-range index. The persistent dispatcher launches 128
threads per CTA and stripes indices with `gridDim.x * blockDim.x`; its configured CTA count is
validated against cooperative-launch occupancy. Before execution it collectively selects one ticket;
after all body work it uses a grid barrier before publishing the completed ticket. It has an
additional empty-ticket acknowledgement barrier so the leader cannot reuse selection state before
all CTAs observed it.

`IndependentContext` derives logical `thread_index` and `block_index` from the logical block size,
not CUDA `threadIdx`/`blockIdx`. `BlockContext::sync_block()` exists in a header but is not a
production generic launch contract; the mapped Runtime rejects non-Independent workloads, and the
resident scope trait marks only Independent as compatible. The isolated `experimental_dispatch.cu`
has an ordinary multi-CTA adapter and a separate one-CTA persistent-style adapter, but neither is
the cooperative multi-CTA Runtime dispatcher and its raw pointer command bypasses EBU.

`SumFloat` is different by design: its ordinary kernel reduces one block; the persistent case has
all resident CTAs publish partials, a grid barrier, and the leader finalize the result. This is a
specific collective, not evidence that user barriers or arbitrary reductions are safe in resident
dispatch. Keep it separate until a distinct collective API is designed.

## ABI and lifetime feasibility

Compile-time typed bindings remove per-kernel host serialization while keeping a bounded generic
ordinary launch ABI. The current executable limit is 128 bytes of aggregate CUDA kernel parameters,
16-byte maximum alignment, and at most three buffer bindings. The third limit matches the existing
submission record's three-reference
capacity; PASS 03 owns any safe generalization to eight. Host-side binding descriptors hold opaque
`BufferHandle`s and access modes; they are never copied as device arguments. Runtime resolves each
binding only after validating owner, generation, liveness and required bytes. The typed CUDA kernel
parameter list then contains device addresses produced from those validated slots plus scalar
values. They are passed individually to the generated kernel, not serialized into a byte buffer.

Ordinary CUDA launch parameters are consumed as enqueue-time parameter data by the tested generated
adapter. Resident command bytes are in the bounded mapped ring; publication
must happen only after the complete function pointer and argument pack are written. The command slot
must not be overwritten until its ticket is observed complete. Buffer references remain pinned
until the same existing completion/failure recovery boundaries as built-in commands. A generic
argument pack does not authorize a pointer; only binding metadata can do that.

CUDA C++ cannot type-enforce a body that indexes outside a binding, lies about access, or uses a
static unmanaged pointer. Those are author contract violations. The runtime can still guarantee
that buffers supplied through its API exist, belong to this Runtime, match their generation, satisfy
declared byte extent, and remain alive until confirmed completion.

## PASS 02 ordinary adapter evidence

The production ordinary adapter is defined in the public CUDA header and instantiated by the client
`.cu` translation unit. Its host thunk receives the stack-resident typed binding tuple and the
validated device addresses resolved by Runtime, materializes typed device parameters, and launches
a 128-thread grid on the opaque Runtime stream. CUDA receives the typed arguments as individual
kernel parameters; the compile-time layout calculation enforces the 128-byte/16-byte limits. The
kernel checks its flat index against the logical work extent and invokes the body with
`IndependentContext`. The Runtime retains unique buffer
references in the normal three-slot `SubmissionRecord`; `wait()` synchronizes the existing stream
and settles that record.

The focused client test uses `AffineBody`, which is not a built-in operation, and `ShiftBody`, a
second developer-defined body. Both are submitted through the public API against Runtime-owned
buffers, with non-default scalar values and CPU oracles. This verifies the ordinary thunk boundary
but does not exercise resident dispatch, device function pointers or a generic command ABI.

## Build, test and sanitizer integration

The project uses CUDA C++20 and CMake/Ninja presets, with architecture `86` in the checked-in
presets. `cudmgkrnl_runtime` and `cudmgkrnl_runtime_test` are static libraries. Existing targets
include host contract tests, GPU lifecycle and mapping tests, reduction tests, public E2E scenarios,
and an isolated raw-pointer mapping test. The runtime test library adds fault hooks and probes; the
public E2E executable links the production Runtime.

`docs/testing.md` describes Compute Sanitizer profiles as opt-in and distinguishes process deadlines
from CUDA retirement evidence. `cudmgkrnl_kernel_api_gpu` joins the serialized CUDA device resource
lock and the existing bounded timeout. On CUDA 13.4.92 / `sm_86` / RTX 3070, its focused Memcheck
and Racecheck runs completed with zero errors and zero hazards. Synccheck was not run. Sanitizer
coverage does not prove correctness for all user kernels or schedules.

## Rejected shortcuts and risks

- Do not store host pointers or `BufferHandle` internals in the device command. Resolve handles in
  Runtime and copy only the validated device address into the compiler-generated pack.
- Do not expose the Runtime stream or a generic `void*` device-address argument to make launches
  convenient. Both bypass the current authority boundary.
- Do not copy user `__global__` code into the resident launch path. The existing resident grid is
  already active; the extension point is a device-callable entry.
- Do not let each body implement its own completion/acknowledgement. The dispatcher owns all
  ticket publication, barriers, completion and cooperative retirement.
- Do not add user barriers to the `Independent` class. A CTA could diverge or fail to rendezvous
  while other CTAs are waiting at dispatcher-level grid barriers, preventing completion forever.
- Do not represent unknown or failed indirect dispatch as completed. Any device-link, entrypoint
  or command decoding error must fail admission before publication where detectable; errors after
  publication retain references until existing recovery confirms retirement.

Remaining risks include CUDA toolchain/architecture portability, executable/device-image lifetime
changes outside Runtime control, and developer bodies with races, unbounded loops or unsupported
CUDA operations. The Independent contract forbids barriers but cannot sandbox device code or preempt
a body that loops forever. Runtime registration is fixed at 64 typed body/argument specializations
per Runtime; expanding that table or adding dynamic unload/reload semantics needs separate design.
