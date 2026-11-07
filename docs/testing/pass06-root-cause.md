# MAPPER PASS 06 root-cause status

## Classification

**Partially isolated; the triggering control-flow defect remains unresolved.** The numerical
discrepancy is reproducible under Racecheck in both the existing mapping integration executable
and focused Runtime-path SAXPY reproducer, but it is intermittent and can move to another element.
A test-only device probe captured the host-published command unchanged, then observed the same worker
execute the target index twice under one leader dispatch selection. A separate instrumented attempt
also stalled during epoch drain after command completion was observed.

## Evidence

- Existing Runtime mapping tests reproduced Racecheck-only numerical mismatches with zero reported
  hazards; uninstrumented Debug and Release passed.
- The focused reproducer validated the initial output upload, used exact binary-fraction inputs,
  submitted one SAXPY command, and found a large error beginning at index 32. The mismatch is not
  explained by float rounding.
- The focused case passed isolated Racecheck, Memcheck, Synccheck, and uninstrumented runs on other
  attempts. This inconsistency means a passing run cannot establish repair.
- Host and worker observations matched operation, ticket, element count, logical block size, alpha
  bits (`0x3f000000`), and input/output pointers. The first output write at index 32 was correct. The
  same CTA 0/thread 32 then recorded a second write for ticket 1, producing the value from applying
  the correct SAXPY twice. The leader selected ticket 1 once.
- One drain timeout snapshot showed published=completed=1, stop=1, kernel_state=1, dispatch exit
  selected, and one of two CTAs at the exit checkpoint. Other runs retired normally. The cause of
  the missing CTA progress is not established; one later drain call exceeded the process bound
  before its internal phase timeout could snapshot the ring.
- The failure moved to indexes 160 and 192 in later runs when another index was observed. Those
  targeted records were correct, which limits the conclusion to the captured index/run.
- Source review found explicit system-scope release/acquire ticket publication and completion,
  plus cooperative grid barriers around command selection and execution. Review alone is not enough
  to prove runtime behavior under the failing instrumented schedule.

## Changes and invariant status

No production ordering, dispatcher, operation, scheduling, or buffer-lifetime code was changed.
No tolerance was widened and no failing workload was skipped. The diagnostic test runtime has an opt-in bounded record for one selected logical index, one record
per physical worker in a 2-CTA grid, leader dispatch count, and per-CTA retirement progress. The
probe uses system-scope atomic stores, no device barrier, and no device sleep. A joined host monitor
observes drain state while a reader lease protects the mapped diagnostic ring until monitor exit.
The public Runtime reproducer validates initial output state, compares against an exact CPU oracle,
and accepts a target index. CTest registers the 2-CTA, 257-element case targeting index 32.

The intended invariant remains: host command payload writes happen before release publication;
workers observe a fully published ticket and common command; all output stores happen before
completion publication; host completion observation precedes submission settlement and unpinning.
The Racecheck discrepancy means that this invariant has not been experimentally qualified for the
reported scenario. No before/after production fix comparison or regression that fails only before a
production repair exists because no repair has been justified.

## Required follow-up

Capture per-command/device-side ticket and argument evidence during the instrumented failure, and
observe dispatcher exit state without adding synchronization that changes the behavior under test.
Reproduce the first mismatch and the drain stall separately. Then determine whether the fault is in
the CPU oracle, payload visibility, cooperative grid progress, or instrumentation support before
making a targeted fix. Until then, do not treat Racecheck application correctness as qualified.
