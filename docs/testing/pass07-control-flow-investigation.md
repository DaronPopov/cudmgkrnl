# MAPPER PASS 07 control-flow investigation

## Environment and starting revision

Starting revision: `e5f0cb9407c3038aea5b75bea572de03418d21c5`, branch `main`. The only pre-existing
working-tree changes were the four deletions under `docs/refactoring/`; they remain excluded.
Hardware/toolchain: NVIDIA GeForce RTX 3070, SM 8.6; driver 615.71.09; CUDA 13.4.92; Compute
Sanitizer 2026.3.0.0. The device showed 0% compute utilization and no unrelated CUDA compute
process. Desktop graphics clients used memory but were not modified.

## Reproducer and commands

The focused executable uses the public Runtime, one epoch, one mapped SAXPY command, an independent
CPU oracle and a readback of every output. The target observation is one selected logical index;
per-CTA progress is held in eight fixed records and per-physical-worker observations in a fixed
1024-slot array. No device trace allocation, trace barrier, or trace sleep is used.

```sh
timeout -k 2s 60s /usr/local/cuda-13.4/bin/compute-sanitizer --tool racecheck \
  --error-exitcode 99 build/pass06-release/cudmgkrnl_racecheck_reproducer --single 2 257 32
```

Before the production fix, a 20-attempt instrumented set completed 16 times, had one numerical
failure and hit the 15-second external deadline three times. The numerical failure moved to index
96: expected `0.921875`, observed `0.46875`. For the oracle's `x=-0.90625`, initial `y=1.375`, and
`alpha=0.5`, `0.921875` is one SAXPY and `0.46875` is the same SAXPY applied a second time. The
selected diagnostic index 32 was recorded once in that particular run; therefore that run proves
duplicate arithmetic at index 96 but does not by itself identify index 96's physical writer.

The separate PASS 06 run targeted at index 32 captured the same physical worker, CTA 0/thread 32,
recording two output transitions under one leader ticket selection. Its first transition was
`2.0 -> 0.546875`; the second was `0.546875 -> -0.90625`. Host/device operation, ticket, count,
geometry, pointers, and alpha bits matched (`0x3f000000`). This is device-path evidence, not merely
a floating-point tolerance issue.

## Phase evidence and drain

Before the fix, a focused two-CTA instrumented drain showed a nonterminal split: CTA 0 last recorded
phase 9 (`before retirement rendezvous`), dispatch iteration 3; CTA 1 recorded phase 10 (`after
retirement rendezvous`), dispatch iteration 2. The kernel state remained running while
`published=completed=1`, `stop=1`, and exit was selected. This progress mismatch is consistent with
participants entering different logical dispatcher generations. The earlier trace did not yet
have the later per-CTA sequence counter; the terminal phase is single-writer and cannot be written
again after that CTA exits, but live-field consistency is treated conservatively.

The final diagnostics use atomically published fields and an odd/even per-CTA sequence counter. A
host snapshot is accepted only when it reads the same even sequence before and after the record.
Worker records have one physical-thread writer and a ready publication. `record_sequence` equals
that worker's selected-index hit count; `dispatch_iteration` and `logical_iteration` distinguish
re-entry at the dispatcher and index-loop levels. The record preserves first and last output bits.

After the targeted change, the focused two-CTA 257-element Racecheck case passed 20/20 bounded
repetitions; every completed run had both CTA records at retired phase, completed ticket 1, and
zero Racecheck hazards. No timeout or numerical failure occurred. A focused one-CTA Racecheck and
four- and eight-CTA Racecheck cases, plus two-CTA mixed-command Racecheck, also passed. Memcheck and
Synccheck passed with zero errors. The reproducer now asserts the target worker's one-hit record,
logical-loop iteration, and all-CTA retirement state on every successful focused run.

## Hypothesis ledger

| Hypothesis | Prediction | Experiment/evidence | Status |
|---|---|---|---|
| H1: leader selects one ticket twice | Leader dispatch count exceeds one for the command | Captured bad run had one leader selection; worker target32 had two writes in a prior run | Rejected as the sole explanation |
| H2: stale dispatch decision crosses loop generations | CTA-local iteration/phase records disagree near empty/exit decisions; a repeated arithmetic result can occur without scalar corruption | Pre-fix drain showed CTA progress at iterations 2 and 3 on different sides of retirement; source audit found the zero-ticket path had no reader acknowledgment | Supported and repaired; repeated post-fix qualification passed |
| H3: index progression itself repeats an index | Same thread's logical-loop iteration repeats for one dispatch | Formula has nonzero stride `gridDim*128`; post-fix target32 records one write at logical iteration 0. Pre-fix exact failing index96 was not selected in that run | Not independently reproduced at index96 |
| H4: trace duplicates one event | Output remains single-application despite hit count two | Prior target32 record showed sequential before/after output bits matching two arithmetic applications; later trace adds per-worker sequence and loop counters | Diagnostic duplication is unlikely; one old run cannot alone prove all cases |
| H5: retirement is independent of numerical failure | Either can occur without the other | Pre-fix numerical mismatch and drain timeout were observed in separate attempts; 20 post-fix runs retired | Separate observations; common zero-decision generation gap explains both paths |
| H6: Racecheck breaks a minimal cooperative kernel | A Runtime-free cooperative kernel reproduces the same phase split | Not run; no tooling limitation is claimed | Unresolved/not needed to justify the source-level repair |

## Synchronization changes

At an empty decision, every CUDA thread copied `dispatch_ticket=0` and then immediately continued.
The leader could begin another selection and overwrite the shared decision before every lagging
CTA/thread had read it. The nonempty path had a later work rendezvous that prevented this reuse; the
empty path did not. Participants could therefore associate a later ticket/exit value with the
previous decision phase and then meet different logical phases at later grid rendezvous.

The fix snapshots `dispatch_ticket` and `dispatch_exit` once immediately after the selection
rendezvous. For a zero ticket that is not an exit, all threads take a new acknowledgment rendezvous
before continuing. The leader cannot select or publish another generation until this rendezvous
completes. A nonzero command keeps its existing work/completion rendezvous, and collective exit
keeps its final retirement rendezvous. This does not change host publication, command payload,
operation body, CTA geometry, or resource-retention behavior.
