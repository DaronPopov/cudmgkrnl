# Execution model

`LogicalGeometry` specifies positive logical work count and logical block size. Ordinary execution
maps one logical item to one physical thread in a conventional grid. The one-CTA experiment uses
physical worker `t` for logical indexes `t, t + blockDim.x, ...`; this is a bijective partition of
the finite index interval `[0, work_items)`. `IndependentContext` reports coordinates derived from
that logical index, not CUDA's physical coordinates.

Both paths run on the caller-provided stream, and their caller must synchronize or otherwise observe
completion before reading outputs or releasing buffers. The test uses `cudaDeviceSynchronize()` as
that observation. No independent completion protocol is implied.

Independent work is the only scope intended for both launch shapes. There is no persistent block
cooperation, grid barrier, shared-memory virtualization, warp scheduling contract, or CUDA dynamic
parallelism. `BlockContext::sync_block()` is a real CTA barrier for ordinary device code, but C++
does not prove all participating threads reach it. A type declaration does not validate arbitrary
raw CUDA synchronization or memory-ordering behavior.

The one CTA is deliberately small-scope evidence, not an efficient large-array scheduler. Future
work may move registered commands into the Runtime's bounded ring only after preserving its existing
ownership and recovery invariants.
