# Execution model

`LogicalGeometry` carries a positive logical work count and logical block size. Both ordinary and
resident implementations form `IndependentContext` from the logical index and logical block size;
the reported logical block/thread coordinates do not claim to be physical CUDA CTA coordinates.
The ordinary CUDA kernel assigns a physical thread to each in-range logical index. The resident
dispatcher has one 128-thread CTA; physical thread `t` processes logical indexes
`t, t + blockDim.x, ...`. This partitions `[0, work_items)` exactly once, including work counts
larger than the CTA.

The Runtime ordinary path launches a conventional mapped CUDA kernel on its owned stream. Inside an
active epoch, the Runtime writes a tagged operation command to its existing bounded mapped ring.
The already-resident dispatcher acquire-observes the publication ticket, copies the command to CTA
shared memory, distributes work, waits until CTA writes are complete, then release-publishes that
ticket as completed. The host acquire-observes completion before settling records and releasing
buffer pins. `wait()` polling and drain/stream synchronization remain the completion authorities.
Multiple commands in an epoch use one dispatcher kernel launch.

Runtime first validates the operation, Independent scope, geometry, scalar schema, handle owner and
generation, and required buffer extent. It resolves the pointers internally and pins unique
allocations for the submission lifetime. SAXPY permits exact input/output aliasing because each
thread reads and writes only its own element; clamped affine rejects aliasing. Unsupported and
invalid commands are rejected before ticket publication. Queue and ring capacities are both
bounded by `RuntimeConfig::submission_capacity`.

The operation bodies use no block barrier. `BlockContext::sync_block()` remains a real CTA barrier
when device code calls it, but Block-scope mapped submissions are rejected. C++ type declarations
do not prove convergence, shared-memory bounds, race freedom, or safety of raw CUDA primitives.
Atomic memory ordering and execution barriers remain distinct CUDA concepts. No grid barrier,
shared-memory virtualization, warp coordination contract, dynamic parallelism, or arbitrary CUDA
kernel adaptation is supported.

The existing resident CTA occupies the Runtime-owned stream while active. Buffer allocation,
transfer, release, and ordinary stream synchronization remain unavailable until it drains. If a
wait/query/drain fails or times out, Runtime retains the command mapping and allocation pins until
real stream completion or safe recovery confirms exit. See [architecture](architecture.md) for
protocol details and [PASS 02 results](pass02-results.md) for what was exercised.
