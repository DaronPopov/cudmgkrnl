# MAPPER PASS 03 synchronization audit

## Scope and result

The single-CTA resident dispatcher used host/device system-scope ticket atomics, one CTA barrier
around command execution, a 50 microsecond host retry delay, and `__nanosleep(1000)` when idle.
PASS 03 adds a cooperative CUDA grid of 1, 2, 4, or 8 CTAs. Grid rendezvous now makes one command
collective and keeps the completion ticket behind every CTA's output writes. The one-CTA default
remains selected unless `RuntimeConfig::persistent_worker_ctas` is changed.

Sleeping is a waiting strategy. It is not a memory fence, completion proof, admission lock, or
barrier. Acquire/release atomics and cooperative grid synchronization provide those properties.

## Mechanism inventory

| Mechanism and source | Participants and purpose | Required guarantee / ordering | Correctness role vs policy | Removal consequence and evidence |
|---|---|---|---|---|
| Runtime mutex, `src/runtime/runtime.cpp` (`Impl::mutex`, submit/status/wait/drain) | Host Runtime callers serialize access to ring mappings, submission records, epoch state, and pins. | Host mutex lock/unlock order protects CPU-owned lifecycle state and keeps a ring pointer valid while observed. | Correctness and lifetime authority. | Removing it requires a distinct lifetime and transaction proof. Existing fault/interleaving tests exercise serialization; multi-CTA submissions continue through this path. |
| Host `cuda::atomic_ref<uint32_t, thread_scope_system>` acquire loads and release stores, `runtime.cpp` (`system_load`, `system_store`, command publish, stop, completion observation) | Host and device share mapped pinned memory. | Command bytes precede host release-store to `published`; device acquire-load of `published` precedes command reads. Device release-store to `completed` follows all output writes; host acquire-load precedes settling records and unpinning. Stop is release/acquire ordered. | Correctness. | Removing acquire/release can expose stale command payload or release buffers before output visibility. Runtime status/wait, wraparound, pinning, drain, and delayed-worker tests exercise ticket settlement. |
| Device system-scope atomics, `src/cuda/persistent_dispatcher.cu` | Cooperative grid leader observes `published`/`stop`, publishes `completed` and `kernel_state`; host observes those fields. | Same system-scope publication/observation relation as above. | Correctness. | Volatile polling is not a replacement. The runtime test delays CTA 1 and verifies status remains Executing, epoch completion does not increment, and buffer release is rejected. |
| Cooperative `grid.sync()`, `src/cuda/persistent_dispatcher.cu` | Every CTA in the cooperative grid participates at the same loop points. | CUDA cooperative grid barrier and memory fence: leader's dispatch ticket/exit decision is visible to every CTA; all command work finishes before the leader publishes completion; completion is visible before any CTA starts reading the next command. | Correctness and forward progress. | Removing a rendezvous can allow divergent command decisions, premature ticket publication, or ring-slot reuse while a CTA still reads it. The cooperative launch API rejects grids larger than the occupancy-derived launch limit; runtime test holds a nonleader CTA before the completion rendezvous. |
| Host `cudaStreamQuery`, `cudaStreamSynchronize`, `src/runtime/runtime.cpp` wait/drain/recovery paths | Runtime host thread asks CUDA whether the persistent launch is still running or has retired. | Query reports stream state; successful stream synchronization is the retirement proof before ring release. Query is not a per-command completion signal. | Query is diagnostic/error observation; sync is required for kernel retirement and safe ring reclamation. | A query may remain NotReady for the entire resident epoch. Removing a query from the command wait loop may defer asynchronous CUDA error detection; it cannot replace the ticket. Drain/recovery synchronization remains unchanged. GPU tests cover timeout/query fault injection and safe retry, but do not inject a physical driver fault. |
| `std::this_thread::sleep_for(50us)`, `Runtime::wait`, startup, drain and auxiliary wait loops in `runtime.cpp` | Host waits between repeated ticket/state observations. | None. Sleep does not establish a happens-before edge. The next atomic acquire/query performs observation. | Backoff/fairness policy only. | Tight polling lowers latency while consuming roughly one host core for each waiter. Measured 1/5/10/50us OS sleeps overshoot requested values. Keep the existing 50us Runtime policy pending broader host contention and energy measurements. |
| Device `__nanosleep(ring->idle_sleep_cycles)`, `persistent_dispatcher.cu` | Cooperative-grid leader pauses between unsuccessful publication checks while the grid waits at the next grid rendezvous. | None. New publication is detected by a later system-scope acquire load. | Device polling backoff and possible power policy only. | Removing it increases repeated load polling; longer delay increases pickup latency. A bounded sweep of 0/100/1000/10000 cycles is included in the benchmark. Keep 1000 as the default; idle power was not measured. |
| Test-only command/exit/worker holds and fault hooks, `src/cuda/persistent_dispatcher.cu`, `src/cuda/persistent_dispatcher.hpp`, `src/testing/` | Test host coordinates with device system-scope flags to pause command pickup, one selected CTA, or retirement. | Atomic release/acquire on the explicit test flags; the test hold is outside the production protocol. | Test mechanism only; absent from production ring and archive. | The CTA 1 hold proves no completion is visible until the delayed worker enters the grid barrier and is released. Drain timeout and wait timeout retain pins, then recovery confirms completion. These are injected software faults, not simulated driver faults. |

## Command-generation and completion order

There is only one collective command in execution at a time. The host still publishes monotonically
increasing `published` tickets into the bounded ring. The grid leader chooses `dispatch_ticket =
completed_local + 1` (or sets `dispatch_exit`) and then the grid rendezvous broadcasts that
decision. Every CTA reads the same command slot and handles physical logical indices
`blockIdx.x * blockDim.x + threadIdx.x + k * (gridDim.x * blockDim.x)`. Since the previous ticket
is not published complete until the full grid rendezvous, Runtime cannot legally reuse that slot
while any CTA reads it.

After each CTA finishes its indices, the first grid rendezvous waits for all output writes and acts
as a grid memory fence. The leader then release-stores the completed ticket. A second grid
rendezvous prevents any CTA from beginning the next command before this publication is done. Host
acquire observation of that ticket is the per-command completion point and releases pins. The
kernel-state exit marker is separate: only successful stream retirement proves the dispatcher no
longer references its mapped ring.

Stop is not a cancellation signal. Drain first closes host admission under Runtime authority, then
release-publishes stop. The leader rechecks `published`; tickets already admitted are processed in
order. The entire grid exits together only when its local consumed ticket reaches the final
published value. A worker cannot independently leave while another still needs it.

## Residency and forward progress

The launcher requires `cudaDevAttrCooperativeLaunch`. It computes the active blocks-per-SM limit
for this kernel and 128-thread block via CUDA occupancy APIs, multiplies that bound by the selected
device's SM count, and rejects a requested CTA count above that bound. It then launches using
`cudaLaunchCooperativeKernel`, whose cooperative grid synchronization requires the whole grid to
be resident. This is the forward-progress argument for the inter-CTA barrier; an occupancy estimate
alone is not used to justify a custom spinning barrier. Concurrent GPU activity can delay launch
admission, but cannot partially schedule a cooperative grid and deadlock this grid at its barrier.

The bound is specific to the selected kernel image, toolkit, device, and resource usage at launch.
It is not a guarantee of an arbitrary number of CTAs or a full-GPU reservation. The tested RTX 3070
accepted 1, 2, 4, and 8 CTAs and rejected 1024. Applications can continue to choose one CTA.

## Host observation experiment

`tests/mapping/pass03_benchmark.cpp` compares the production Runtime wait loop (50us sleep plus
stream query), tight `Runtime::status()` polling, 1/5/10/50us status-poll sleeps, and a bounded
64-poll adaptive backoff. It reports wall percentiles, process CPU time, poll iterations, and
observed sleep time. The production wait loop's internal polling count is intentionally reported as
unavailable; it is not instrumented. CUDA events recorded behind this still-running dispatcher
cannot complete per command: the event is ordered after the resident kernel and signals only after
the kernel exits. Stream queries are likewise not per-command tickets.

The default stays at 50us. Tight polling measured lower median ticket-observation latency, but spent
nearly one CPU core. Short sleeps had much lower process CPU cost and roughly 53/57/62us observed
median sleep durations for requested 1/5/10us. Scheduler outliers in the 2ms range appeared under
the active desktop/GPU load. No policy was selected from latency alone.

## Limits

The grid rendezvous is internal dispatcher coordination. It does not provide a user grid barrier,
virtual logical CTA, shared memory across logical CTAs, BlockContext support, or arbitrary CUDA
synchronization semantics. Only built-in Independent-scope operation bodies are dispatched.
