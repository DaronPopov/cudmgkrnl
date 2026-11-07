# MAPPER PASS 06 root-cause status

## Classification

**Unresolved; no production or test-oracle defect is confirmed.** The numerical discrepancy is
reproducible under Racecheck in both the existing mapping integration executable and the focused
Runtime-path SAXPY reproducer, but it is not yet repeatable on every attempt. A separate
instrumented attempt also stalled during epoch drain after command completion was observed.

## Evidence

- Existing Runtime mapping tests reproduced Racecheck-only numerical mismatches with zero reported
  hazards; uninstrumented Debug and Release passed.
- The focused reproducer validated the initial output upload, used exact binary-fraction inputs,
  submitted one SAXPY command, and found a large error beginning at index 32. The mismatch is not
  explained by float rounding.
- The focused case passed isolated Racecheck, Memcheck, Synccheck, and uninstrumented runs on other
  attempts. This inconsistency means a passing run cannot establish repair.
- A Racecheck repetition stopped in `drain_epoch()`. The drain path has a 10-second monotonic
  deadline, but exception unwinding can enter Runtime destruction while stream completion remains
  uncertain. The outer process deadline contained the owned test process. This observation does not
  establish whether the cooperative kernel, instrumentation, or another condition prevented exit.
- Source review found explicit system-scope release/acquire ticket publication and completion,
  plus cooperative grid barriers around command selection and execution. Review alone is not enough
  to prove runtime behavior under the failing instrumented schedule.

## Changes and invariant status

No production ordering, dispatcher, operation, scheduling, or buffer-lifetime code was changed.
No tolerance was widened and no failing workload was skipped. The only implementation change is a
small diagnostic test executable with a public Runtime path, pre-execution output readback, exact
CPU oracle, focused geometry option, and phase messages. CTest registers its bounded 2-CTA,
257-element focused case.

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
