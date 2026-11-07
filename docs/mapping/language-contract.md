# Mapping language contract

The initial public surface is `cudmgkrnl/mapping/{contract,context,geometry,kernel}.hpp`.
`MappedKernel<Body, ExecutionScope>` records a body type and a declared scope. `IndependentContext`
offers logical `global_index()`, `thread_index()`, `block_index()`, and `block_size()`. It deliberately
has no `sync_block()` member. `BlockContext` exposes `sync_block()` using CUDA `__syncthreads()`;
`BlockContract` is statically marked ineligible for the experimental persistent backend.

Example:

```cpp
namespace cm = cudmgkrnl::mapping;
struct Saxpy {
  __device__ void operator()(cm::IndependentContext ctx, const float* x, float* y,
                             float alpha, int count) const {
    auto i = ctx.global_index();
    if (i < static_cast<unsigned>(count)) y[i] = alpha * x[i] + y[i];
  }
};
using SaxpyKernel = cm::MappedKernel<Saxpy, cm::ExecutionScope::Independent>;
static_assert(cm::PersistentCompatible<SaxpyKernel>);
```

The internal experiment currently registers two fixed body schemas in a CUDA translation unit.
Its `Operation` switch connects those bodies to a bounded, trivially-copyable command. A third
operation requires a body, a payload schema, validation, and cases in the ordinary/resident kernels.
This is explicit compile-time linkage, not dynamic loading or arbitrary third-party registration.

The type boundary rejects calls to a missing member at compile time. In particular,
`IndependentContext::sync_block()` is ill-formed. C++ types do not prove barrier convergence,
shared-memory bounds, race freedom, or correct use of native CUDA atomics. Atomic memory ordering
and execution barriers are separate CUDA concepts. Native atomics, inline assembly, CUDA barriers,
and other primitives inside developer code are not audited by this library. No custom atomic API or
grid synchronization is provided.

Build with C++20 and NVCC. `BlockContext` is only an ordinary-CUDA contract surface; this pass does
not register or execute a block-scope operation.
