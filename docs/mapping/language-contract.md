# Mapping language contract

The public headers are `contract.hpp`, `context.hpp`, `geometry.hpp`, `kernel.hpp`, and
`workload.hpp`. `MappedKernel<Body, Scope>` names a device body and declared scope. The initial
Runtime operation set is an explicit descriptor API:

```cpp
namespace cm = cudmgkrnl::mapping;
cm::MappedWorkloadDescriptor work{};
work.operation = cm::Operation::Saxpy;
work.scope = cm::ExecutionScope::Independent;
work.input = x_handle;
work.output = y_handle;
work.geometry = {count, 128};
work.alpha = 2.0F;
auto submission = runtime.submit(epoch, work);
runtime.wait(submission);
```

`IndependentContext` exposes `global_index()`, `thread_index()`, `block_index()`, and `block_size()`
in logical coordinates. It has no `sync_block()` member, so an attempted barrier call on that
context is rejected by the compiler. `BlockContext` exposes `sync_block()` through CUDA
`__syncthreads()`, but MAPPER PASS 02 rejects Block scope for mapped Runtime submissions. The
`PersistentCompatible` concept currently admits only Independent scope.

The stable operation identities are `Saxpy = 2` and `ClampedAffine = 3` (legacy `AddFloat = 1` is
in the private device protocol). SAXPY uses `input` read and `output` read/write with finite `alpha`;
exact `input == output` aliasing is supported. Clamped affine uses input read and output write with
finite `scale`, `bias`, `lower`, and `upper`, requiring `lower <= upper`; aliasing is rejected.
Both use positive work count and logical block size. Buffer extents are validated against the
logical count.

The descriptor is typed and contains opaque Runtime buffer handles rather than arbitrary bytes or
device pointers. `runtime.submit(work)` uses the current Runtime regime: ordinary CUDA when no epoch
is active and its resident ring when one is active. `runtime.submit(epoch, work)` explicitly requires
the current active epoch. Completion is observed through the established submission handle, status,
and wait methods. No silent backend switch occurs after rejection.

The type system enforces capability visibility, not full correctness. It cannot prove every thread
reaches a barrier, control-flow uniformity, memory bounds, data-race freedom, or that native CUDA
atomics and other raw CUDA operations match a declared contract. Execution synchronization and
memory ordering (atomic scope/order and visibility) are separate concepts. The mapper does not
validate arbitrary CUDA constructs embedded in developer bodies and exposes no grid synchronization
or custom atomic model.

Only the built-in operation bodies are linked into the dispatcher image. Adding another compatible
operation requires explicit operation identity/schema, host validation and handle binding, a shared
device body, and an ordinary/resident dispatch case. This is not runtime loading of arbitrary
third-party kernels.
