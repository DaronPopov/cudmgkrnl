# PASS 09 reduction design

## Authority and representation

SumFloat enters through `Runtime::submit(mapping::SumFloatDescriptor)` and its epoch overload. It uses the existing submission records, command ring, Runtime stream, pin counts, epoch sequencing, and failure recovery. It is not encoded as an independent elementwise mapping. `DeviceOperation::SumFloat` is a collective dispatcher command.

The persistent ring owns a fixed 1024-element double partial array, sufficient for the Runtime's accepted cooperative CTA ceiling. It is allocated as part of the existing mapped host ring, not per command. The ring remains alive until dispatcher retirement has been confirmed; uncertain recovery keeps it retained under the existing conservative policy. A command reuses these partial locations only after the previous command has passed the existing grid-wide work and completion barriers.

## Ordinary execution

Without an active resident epoch, the Runtime launches one conventional 128-thread CUDA block on its owned stream. The block distributes the input over its threads, reduces in double, and thread zero overwrites output[0]. Existing submission pinning retains both buffers until normal stream completion is observed.

## Resident execution and synchronization

The selection and empty-ticket acknowledgement barriers from PASS 07 are unchanged. After every CTA snapshots the same command, the SumFloat branch is uniform across the grid.

1. Every thread accumulates its grid-strided subsequence in double.
2. Five warp shuffle stages reduce each warp; lane zero writes its warp result to four shared-memory slots.
3. `__syncthreads()` joins all 128 threads and makes the four shared values visible. It is unconditional, including CTAs with no assigned input values.
4. Warp zero reduces the four values; CTA thread zero release-stores its one partial to the Runtime-owned ring.
5. A `grid.sync()` joins every participating CTA before any final read. Every CTA follows this branch, including zero-work CTAs. This prevents leader progress while a contribution is withheld.
6. Grid thread zero acquire-loads the CTA partials in CTA index order, accumulates in double, and writes the float output.
7. The pre-existing work-completion `grid.sync()` follows the final write. Only then does the existing leader publish the completed ticket, followed by its separate completion-publication grid barrier.

The reduction adds no barrier in the ordinary independent-operation branch. It adds no dispatcher generation or scheduler. The fixed grid has 128 threads per CTA; zero, one, or partial-warp logical assignments do not alter synchronization participation. System-scope atomics publish ring partial values; the cooperative grid rendezvous orders completion of all partial writes before the final reader. The final device output store is ordered before completed-ticket publication by the existing work grid barrier.

## Numerical and failure limits

Double intermediates reduce error for the supported float32 input range but do not make addition associative or bitwise deterministic across CTA counts. The final conversion can overflow for sufficiently large sums. Runtime does not scan inputs for NaN/infinity. No unordered floating-point global atomic is used.

No new recovery behavior is introduced. Input/output allocations remain pinned by the submission record; the ring and partial storage remain retained with the resident kernel on uncertain completion. Drain and shutdown still rely on confirmed kernel retirement before ring reclamation.
