# Execution model

`LogicalGeometry` carries a positive logical work count and logical block size. Both ordinary and
resident implementations form `IndependentContext` from the logical index and logical block size;
the reported logical block/thread coordinates do not claim to be physical CUDA CTA coordinates.
The ordinary CUDA kernel assigns a physical thread to each in-range logical index. The resident
dispatcher uses `B = RuntimeConfig::persistent_worker_ctas` cooperative CTAs and `T = 128` threads
per CTA. Physical `(b,t)` processes logical indexes `b*T + t + k*(B*T)`. This partitions
`[0, work_items)` exactly once, including workloads larger than the full worker group. The default
remains `B=1`; only Independent operations can use this mapping.

The Runtime ordinary path launches a conventional mapped CUDA kernel on its owned stream. Inside an
active epoch, the Runtime writes a tagged operation command to its existing bounded mapped ring.
The already-resident dispatcher uses cooperative launch. Its grid leader acquire-observes the
published ticket and selects the next command or collective exit. A cooperative grid rendezvous
makes that decision visible to every CTA. Each participant snapshots the decision fields. When the
ticket is zero and exit is not selected, a second rendezvous acknowledges that every participant
consumed the empty decision before the leader can reuse those fields for a later generation. Each
CTA reads the same bounded ring slot and processes its strided logical indices. A grid rendezvous
waits for every worker's output stores before the leader release-publishes completion; a second
rendezvous prevents another CTA from beginning the next command before that publication. The host
acquire-observes the ticket before settling submissions and releasing buffer pins. Multiple
commands in an epoch use one dispatcher launch.

The empty-decision rendezvous repairs a dispatch-generation reuse gap found during PASS 07. A
focused two-CTA Racecheck reproducer passed 20 bounded repetitions after the repair; this is finite
device-specific evidence, not proof for all hardware or schedules. See the [PASS 07 invariants](../testing/pass07-synchronization-invariants.md),
[control-flow investigation](../testing/pass07-control-flow-investigation.md), and
[results](../testing/pass07-results.md).

Runtime first validates the operation, Independent scope, geometry, scalar schema, handle owner and
generation, and required buffer extent. It resolves the pointers internally and pins unique
allocations for the submission lifetime. SAXPY permits exact input/output aliasing because each
thread reads and writes only its own element; clamped affine rejects aliasing. Unsupported and
invalid commands are rejected before ticket publication. Queue and ring capacities are both
bounded by `RuntimeConfig::submission_capacity`.

The built-in operation bodies use no user block barrier. The dispatcher grid rendezvous is internal
to scheduling and completion; it does not grant user kernels a grid barrier or turn a logical block
into a physical CTA. `BlockContext::sync_block()` remains a real CTA barrier when device code calls
it, but Block-scope mapped submissions are rejected. C++ type declarations do not prove
convergence, shared-memory bounds, race freedom, or safety of raw CUDA primitives. Atomic memory
ordering and execution barriers remain distinct CUDA concepts. No shared-memory virtualization,
warp coordination contract, dynamic parallelism, or arbitrary CUDA kernel adaptation is supported.

`mapping::SumFloatDescriptor` is a distinct collective command. Ordinary execution launches a
single 128-thread reduction block. Resident execution accumulates per-thread values in double,
reduces each CTA through warp shuffles/shared memory, publishes one partial per CTA in Runtime-owned
ring storage, and uses a cooperative grid rendezvous before the leader combines partials and writes
the scalar result. The existing work-completion barrier follows this write before completed-ticket
publication. All resident CTAs participate even when they own no input elements. The reduction
does not reuse IndependentContext semantics; see the [PASS 09 design](pass09-reduction-design.md).

The cooperative resident grid occupies the Runtime-owned stream while active. Buffer allocation,
transfer, release, and ordinary stream synchronization remain unavailable until it drains. If a
wait/query/drain fails or times out, Runtime retains the command mapping and allocation pins until
real stream completion or safe recovery confirms exit. The worker count is bounded to 1..1024 and
validated against the selected device's cooperative-launch support and occupancy limit. See
[architecture](architecture.md), the [synchronization audit](pass03-synchronization-audit.md), and
[PASS 03 results](pass03-results.md) for protocol details and evidence. PASS 04's
[scheduling analysis](pass04-scheduling-analysis.md) and
[performance report](pass04-performance.md) record the source audit and contested-GPU limit;
they do not change the worker or wait-policy defaults.

MAPPER PASS 08 adds regression coverage without changing this protocol. The permanent focused
2-CTA/257-element target-index trace checks one write, ticket/scalar identity, logical iteration,
and collective retirement. Ordinary Runtime mapping tests span 34 logical sizes and 1/2/4/8 CTAs,
test 16/32/46/64 candidates through occupancy validation, cross the configured command ring with
10,000 ordered commands, and retire 100 sequential epochs. See the
[PASS 08 correctness matrix](../testing/pass08-correctness-matrix.md) and
[results](../testing/pass08-results.md) for current device evidence and its limits.
