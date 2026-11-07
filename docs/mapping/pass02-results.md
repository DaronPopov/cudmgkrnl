# MAPPER PASS 02 results

**Status: PARTIALLY QUALIFIED.**

Starting revision: `e42211d0b2fd451f9492ce0b1496378856927bfc` (`main`). Ending changes are in the
working tree based on that revision. Pre-existing local CMake/test decomposition changes and
deleted refactoring notes were preserved. The requested old refactoring files were absent from this
checkout.

## Public interface and command lifecycle

`include/cudmgkrnl/mapping/workload.hpp` adds `MappedWorkloadDescriptor`, with stable operations
`Saxpy` and `ClampedAffine`, Independent scope, input/output `BufferHandle`s, logical geometry, and
typed scalar fields. `Runtime::submit(descriptor)` uses the Runtime's active regime; the explicit
`Runtime::submit(epoch, descriptor)` requires the active epoch. Legacy `WorkloadDescriptor` and
AddFloat APIs remain available.

For mapped workloads Runtime validates operation/scope, positive bounded geometry, finite scalars,
clamp order, handle runtime owner/generation/liveness, and byte extents before record reservation or
publication. Exact SAXPY input/output aliasing is allowed; clamped affine aliasing is rejected. It
resolves pointers internally, reserves an existing bounded submission record, pins unique handles,
constructs the command, then either launches on the owned stream or release-publishes into the
existing ring. `observe_persistent()`, `status()`, `wait()`, drain, and shutdown remain the existing
completion and retirement authorities. Buffer pins are released only after ordinary stream
completion or observed resident tickets/confirmed retirement.

The ring command moved from 32 bytes (three device pointers and an element count) to an asserted
48-byte, 8-byte-aligned tagged record: operation ID, logical block size, count, and a fixed union
whose largest member is two pointers plus four scalars. Field offsets, command size, command-array
offset, and total ring size are compile-time asserted in `src/cuda/persistent_dispatcher.hpp`. Ring capacity, ticket protocol, mapped allocation
ownership, system-scope acquire/release publication, and stop/drain lifecycle are unchanged. This is
an internal protocol revision, not binary ABI preservation.

`src/cuda/mapped_operations.cuh` contains shared AddFloat, SAXPY, and clamped affine device bodies.
`kernels.cu` invokes mapped bodies for ordinary mapped launches; the existing persistent dispatcher
selects the same bodies after consuming commands. The PASS 01 standalone experiment delegates to the
shared SAXPY and affine bodies, but remains a distinct internal raw-pointer test path, not a public
Runtime API.

## GPU evidence

On NVIDIA GeForce RTX 3070, SM 8.6, CUDA 13.4, `tests/mapping/runtime_mapping_tests.cpp` passed
ordinary and resident CPU-oracle parity at element counts 1, 7, 31, 32, 33, 127, 128, 129, 777,
1024, 4097, and 65536. The resident test submits 48 alternating SAXPY/transform commands inside
one epoch, in two bounded batches that wrap the 32-slot ring, waits on the existing handles, and
verifies exactly one dispatcher launch and 48 published/completed command tickets. It also covers
exact in-place SAXPY, transform alias rejection,
invalid scope/opcode/geometry/scalars, stale/foreign/undersized handles, foreign and retired epoch
rejection, bounded submission capacity, buffer pinning/release, pending-work shutdown, and injected
mapped wait-timeout, wait-query, drain-timeout, and recovery-sync failures. These fault decisions are test-hook injections; physical
driver query/synchronization failures were not induced.

The test-linked path confirms that a mapped command executes inside the already-launched resident
dispatcher: command dispatch in `persistent_dispatcher.cu` contains no child-kernel launch, and
`kernel_launch_count` does not change across the 48 submissions. The production runtime still has
one dispatcher and one command ring.

## Initial latency baseline

`tests/mapping/mapping_benchmark.cpp` measures 128-element commands with preallocated buffers. It
discards five warmups, records 50 samples, times Runtime admission separately from submit-to-
completion, and reports batches of eight commands. Results from this RTX 3070 run:

| Backend / operation | Admission median / p95 (ms) | Submit-to-completion median / p95 (ms) | Batch commands/s |
|---|---:|---:|---:|
| Ordinary SAXPY | 0.002358 / 0.007374 | 2.252875 / 2.608093 | 3,502 |
| Ordinary transform | 0.001990 / 0.007033 | 2.252855 / 2.400140 | 3,471 |
| Resident SAXPY | 0.000212 / 0.000263 | 0.102582 / 0.104449 | 42,687 |
| Resident transform | 0.000213 / 0.000437 | 0.102619 / 0.104160 | 40,873 |

These figures are from the Release benchmark executable; a repeated run produced similar medians.
Ordinary stream synchronization on this host showed millisecond latency in this run. Resident
completion numbers include host polling at 50 microsecond intervals; they are not
GPU-event kernel timings. The batch rate includes Runtime host submission, ticket observation, and
wait overhead. 510 commands were published/completed with one persistent-kernel launch. These
small-workload numbers are descriptive and show the cost of the current polling/one-CTA regime; no
speedup is claimed.

## Validation status and limits

Fresh Debug and Release configurations each built and passed CTest 6/6, including a dedicated
Runtime mapping GPU test executable and the existing GPU lifecycle/fault suite. The production-only
`BUILD_TESTING=OFF` build passed.
Public E2E correctness passed 5/5, integration 10/10, seeded stress 1/1 with 2,000 iterations, and
soak 1/1 with 10,000 iterations on the RTX 3070. A standalone public-header consumer compiled and
linked against the production Runtime library. `nm -C` found no test-hook symbols in that archive.
NVCC rejected `IndependentContext::sync_block()` as a missing member. Physical CUDA and all software
validation referenced here were performed in this pass.

The production API supports only the three fixed operations, Independent scope, one CTA, and host
observation through existing wait/status mechanisms. No arbitrary body loading, block
synchronization, multi-CTA scheduling, or new atomic model is implemented.

PASS 03 should add mapped operations to public E2E scenarios and benchmark reporting, formalize a
shared operation registration table to reduce explicit switch maintenance, and consider an event or
adaptive polling strategy only after measuring the current completion-observation cost. Preserve the
existing Runtime lifecycle and avoid broad dispatcher redesign.
