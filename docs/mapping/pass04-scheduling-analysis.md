# MAPPER PASS 04 scheduling analysis

## Scope and evidence boundary

This report audits the PASS 03 source at revision `57f04d784bafb70deb197a3876112c89b2cb2f60`.
It does not claim a PASS 04 performance measurement. On 2026-11-07, `nvidia-smi` reported the
RTX 3070 at 100% utilization, 55 C, 70 W, and 575 MiB used. The compute-process list included PID
53561 (`/tmp/cudmgkrnl-mapper-pass01/cudmgkrnl_runtime_gpu_tests`), running for 3 h 47 min and
using 186 MiB; its host process was at 100% CPU. It was left untouched. The GPU therefore was not
isolated, and added benchmark load would further interfere with that process and the desktop.

The checkout is `main` at the PASS 03 commit. Existing unstaged test-source decomposition and
refactoring-note deletions are user work and were preserved. CUDA 13.4.92 (`nvcc`), driver
615.71.09, CMake 4.2.3, GCC 15.2.0, RTX 3070 / SM 8.6 / 46 SMs are installed. The existing
Release build cache uses Release mode; a PASS 04 fresh build and measurements have not yet been
performed.

## Existing scheduling algorithm

`src/cuda/persistent_dispatcher.cu` launches one cooperative grid of 128-thread CTAs. CTA 0/thread
0 is the leader. For each iteration, it acquire-loads the published host ticket and stop flag,
chooses one ticket or an exit decision, and writes the dispatch fields. All CTAs rendezvous before
reading that decision. For a command, each CTA copies the shared command and executes indexes
`blockIdx.x * blockDim.x + threadIdx.x + k * gridDim.x * blockDim.x`. The grid then rendezvous;
the leader release-stores the completed ticket; a further grid rendezvous keeps the next iteration
behind that publication. Only one command is collectively active.

The launcher checks cooperative-launch support and calls
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the compiled kernel at 128 threads, multiplies
that number by the device SM count, rejects a larger requested grid, and launches with
`cudaLaunchCooperativeKernel`. Runtime configuration separately rejects zero and counts over its
configured hard bound. This is the residency/forward-progress basis for the grid barrier; do not
replace it with an unconstrained spin barrier. Occupancy is a limit for this exact kernel image and
device, not a claim that one CTA per SM is optimal.

## Grid rendezvous inventory

| Location | Participants | Purpose and invariant |
|---|---|---|
| Kernel entry, before the loop | Entire cooperative grid | Publishes leader's active kernel-state marker before normal dispatch begins. |
| After leader chooses dispatch ticket or exit (`grid.sync()` following the publication/stop loads) | Entire grid | Every CTA must observe the same command generation or exit decision before proceeding. Also separates leader writes to dispatch metadata from CTA reads. |
| Test-only command-hold rendezvous | Entire grid, compiled only with `CUDMGKRNL_TESTING` | Keeps test workers behind an injected hold; not present in production. |
| After each CTA finishes its assigned indexes | Entire grid | Prevents completion publication while any CTA is still executing or storing output; cooperative grid memory ordering is part of this boundary. |
| After leader release-publishes `completed` | Entire grid | Keeps the next collective dispatch behind ticket publication and protects command sequencing. A following decision barrier may provide a candidate fusion point, but equivalence has not been proved or benchmarked. |
| Exit rendezvous before leader publishes stopped state | Entire grid | Ensures all workers have left the command loop before kernel-state retirement is advertised. |

Production pays three grid rendezvous per command iteration: decision, work completion, and
post-completion. An idle loop still pays its decision rendezvous after the leader's optional
`__nanosleep`. Startup and retirement add their own rendezvous. Test builds add a hold rendezvous.
These source-level counts are not a measurement of their duration. No device timestamps were added,
and no host/GPU clock relationship is assumed.

### Candidate barrier fusion

The post-completion barrier is a plausible optimization candidate because all CTAs have already
finished computation at the preceding grid barrier, and the next iteration has a grid rendezvous
after the leader writes its next dispatch decision. The current barrier may therefore be fusible
with the next decision rendezvous. However, the proof must account for every CTA's local ticket
state, command-slot reuse, system-scope host publication, leader decision visibility, stop/drain,
and fault holds. No barrier was removed: there is no uncontended A/B timing or focused delayed-worker
and drain validation for a changed protocol. The barriers remain the correctness baseline.

## Idle behavior

While no command is available, only the leader checks publication/stop, then optionally executes
`__nanosleep(ring->idle_sleep_cycles)` before the decision rendezvous. Other CTAs remain resident
and wait at the rendezvous. Device sleep is a backoff policy, not a fence. The acquire load and the
collective protocol remain necessary regardless of the delay. PASS 03's 0/100/1000/10000-cycle
sweep showed similar medians near 7 microseconds under its shared-GPU conditions and a worse upper
tail at 10000 cycles; it did not measure idle power or isolate the scheduler's SM activity. The
1000-cycle default is unchanged. PASS 04 did not rerun this sweep because the device was already
fully occupied by an unrelated long-running process.

## Host completion observation

`Runtime::wait()` observes the completed ticket with system-scope acquire semantics, checks the
CUDA stream for asynchronous errors, enforces its deadline, then applies the selected sleep policy.
Ticket observation is the per-command completion authority; stream query is not. The Runtime mutex
remains held during `wait()`, protecting submission generation and ring lifetime. Consequently,
concurrent Runtime calls serialize behind a wait; a multi-thread policy benchmark must measure this
actual public behavior and cannot infer it from independent `status()` polling.

PASS 03 compared the fixed 50 us Runtime sleep, tight status polling, short requested sleeps, and
adaptive polling. Its shared-environment observations were about 103 us median for the fixed sleep
(about 2 us process CPU), 6.5 us for tight polling (about 6.5 us CPU), and a bimodal 11-63 us for
adaptive (about 11 us CPU). Requested 1/5/10 us OS sleeps were observed around 53/57/62 us. These
are historical, contested-device figures, not PASS 04 replications. Tight polling is not made the
default: its isolated latency advantage consumes substantially more host CPU and can hurt fairness.
The fixed 50 us default and opt-in adaptive mode remain unchanged.

CUDA events behind the resident kernel cannot report individual command completion because the
dispatcher has not exited. Removing `cudaStreamQuery()` from a command wait could defer error
observation, but stream query cannot replace ticket completion. Stream synchronization remains the
required proof of dispatcher retirement before ring reclamation.

## PASS 04 decision

No scheduling or waiting protocol change is justified by the available clean evidence. The highest
priority experiment is an A/B of post-completion barrier fusion against the current three-barrier
per-command protocol, using a no-op/minimal command and delayed-worker, timeout, ring-wrap, and drain
tests. Run only after capturing an isolated baseline. Dynamic worker participation is not proposed
for this pass; it would change the collective forward-progress and completion argument.
