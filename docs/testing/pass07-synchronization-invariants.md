# MAPPER PASS 07 synchronization invariants

This records the source-level protocol and the evidence collected on CUDA 13.4.92, driver
615.71.09, Compute Sanitizer 2026.3.0.0, and an RTX 3070 (SM 8.6). A source argument is not by
itself experimental proof; test results are listed separately.

## Invariants and ownership

| Invariant | Owner and shared state | Writers/readers and ordering | Failure case and coverage |
|---|---|---|---|
| A. Publish a complete command before its ticket | Runtime host, `commands[]`, `published` | Runtime writes the slot, then system-scope release-stores `published`. The leader system-scope acquire-loads it. The selected command is consumed before completion and slot reuse. | Submission/mapping tests and focused SAXPY. Before this pass, downstream worker decision reuse was not acknowledged on the empty path. |
| B. One dispatch generation per grid phase | Dispatcher, `dispatch_ticket`, `dispatch_exit` | CTA 0/thread 0 writes both fields; `grid.sync()` publishes them. Each participant snapshots them after that rendezvous. The new zero-ticket acknowledgment rendezvous prevents the leader from replacing an empty decision before all participants have read it. | Focused two-CTA Racecheck reproduced numerical mismatch and drain timeout before the fix; the focused case is repeated after it. |
| C. Exactly-once logical indexes | Dispatcher and mapped operation body | Physical worker `(b,t)` starts at `b*128+t`, increments by `gridDim.x*128`, and executes only while `< element_count`. This gives each in-range index one residue-class owner, assuming all workers use the same selected command. | Boundary sizes and 1/2/4/8 CTAs; focused worker observation captures selected index, ticket, dispatch iteration, logical iteration and output bits. |
| D. Output writes precede completion | Cooperative grid and Runtime | Every worker finishes its loop before the work `grid.sync()`. CTA 0/thread 0 then release-stores `completed`; a second grid rendezvous prevents the next command phase from overtaking that store. Host acquire-loads completion before settling submissions. | Delayed-worker, mapped completion and CPU-oracle tests. |
| E. Command slot and buffers remain live | Runtime submission records and buffer pins | Host advances a bounded ring ticket only after acquiring the Runtime lock and pins referenced allocations until completion is acquired and the record settles. Drain also synchronizes the Runtime-owned stream before freeing the mapped ring. | Capacity, pinned-release, stale-handle, drain and recovery tests. |
| F. Ring generations remain distinct | Runtime ticket and ring capacity | Tickets are monotonically published within an epoch; slot is `(ticket-1) % capacity`. The selected ticket is kept in each worker's local variable through completion. An empty decision is now acknowledged before the leader can publish the next generation. | Ring wraparound and repeated epochs in existing suites. 32-bit ticket exhaustion remains outside practical test coverage. |
| G. Every grid rendezvous has compatible participation | Cooperative dispatcher | All threads execute startup, selection, work-completion, completion-publication and retirement rendezvous. Test-only command/worker holds keep all participants on their corresponding branch. The new empty-decision rendezvous is taken only after all threads read the same barrier-published zero decision. | Per-CTA phase records and full GPU CTest. Racecheck reports hazards separately from application correctness. |
| H. Stop drains accepted work and retires collectively | Runtime and dispatcher | Runtime release-stores `stop`; leader acquire-loads it and rechecks `published`. It selects pending tickets before exit. All CTAs take the exit decision and final grid rendezvous; Runtime confirms kernel state and stream synchronization before freeing the mapped ring. | Focused two-CTA repeated drain, shutdown, delayed worker and fault/recovery tests. |
| I. Uncertain GPU state retains resources | Runtime | Timeout, query error and recovery-sync error mark the epoch failed. The mapped ring and buffer pins remain retained until stream completion or recovery confirms retirement. A process deadline is containment, not proof of retirement. | Fault-injection tests plus bounded process deadlines. |

## Cooperative barrier audit

The dispatcher uses these production rendezvous (plus the conditional empty-decision acknowledgment):

1. **Startup:** all threads rendezvous after the leader publishes `kernel_state=1`.
2. **Decision publication:** all threads rendezvous after the leader writes `dispatch_ticket` and
   `dispatch_exit`.
3. **Empty-decision acknowledgment (new):** only a uniform zero-ticket, non-exit decision takes
   this rendezvous. Each thread has already copied the decision to locals; it prevents the leader
   from writing a later generation until all have reached the acknowledgment.
4. **Work completion:** all threads rendezvous after their bounded strided loop and any test worker
   hold. It orders output writes before completion publication.
5. **Completion publication:** all threads rendezvous after the leader release-stores `completed`.
6. **Retirement:** all threads rendezvous after the collective exit branch and before the leader
   release-stores `kernel_state=2`.

In test builds, the leader's command hold is followed by an additional rendezvous before work so all
threads acknowledge the held command. The hold does not add an asymmetric barrier branch. No trace
barrier or device sleep was added. The diagnostic uses single-writer per-worker/per-CTA records and
atomic fields; CTA progress snapshots use a bounded sequence counter to reject torn live reads.

## Ordering boundaries

Host release/acquire atomics communicate with the device at system scope for mapped ring fields.
`grid.sync()` is the grid-wide execution and memory visibility boundary for device participants;
it is not substituted for host/device publication. The host observes command completion through a
system-scope acquire and observes dispatcher retirement through `kernel_state` plus successful
stream synchronization. These remain distinct events.
