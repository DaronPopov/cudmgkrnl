# MAPPER PASS 06 results

## Qualification

**PARTIALLY QUALIFIED.** Test-only device observations show a correct published SAXPY command
(alpha bits `0x3f000000`, matching pointers) and, in one Racecheck run, two writes from CTA 0/thread
32 for ticket 1 while the leader selected the ticket once. The first result was correct; the second
was the same SAXPY applied again. The precise control-flow cause remains unknown. An earlier drain
stall snapshot showed only one of two CTAs at the exit checkpoint. No production fix is claimed,
and Racecheck correctness is not qualified.

## Revision and files

Starting revision: `e2555eaa36993b639eec098219673e476df4f40b` (`main`). The ending revision is the
published PASS 06 commit reported in the delivery summary. PASS 06 adds the focused reproducer, opt-in test-only dispatcher/worker observations, a joined drain
monitor with a bounded reader lease, CTest registration, the three PASS 06 reports, and updates to
`docs/testing.md` and `docs/mapping/execution-model.md`. Four pre-existing deletions under
`docs/refactoring/` are unrelated and remain excluded.

## Validation

- Fresh Debug and Release PASS 06 trees were configured for SM 8.6. The focused reproducer compiled
  in both configurations.
- Existing Runtime mapping integration test: Debug and Release uninstrumented passed; Racecheck
  reproduced a numerical mismatch in both.
- Focused Release case, two CTAs and 257 elements: Racecheck reproduced a numerical mismatch with
  zero hazards and captured two writes at index 32 under one leader dispatch. Other targeted Racecheck
  attempts passed, including six monitored retirement runs; this is intermittent evidence, not
  qualification. Current Memcheck and Synccheck runs passed with zero errors.
- Focused Debug and Release uninstrumented cases passed.
- A bounded Racecheck attempt previously reached its outer deadline during drain; the test-owned
  sanitizer process tree exited with no survivor. The joined monitor now prints live dispatcher and
  CTA exit state during prolonged drain, while the ring lease prevents use-after-free. Six subsequent
  monitored drain attempts retired normally.
- The broad focused size/repeated-command Racecheck matrix exceeded its 180-second process bound.
- Full Debug CTest passed 8/8; full Release CTest passed 8/8.
- Public E2E correctness passed 5/5 scenarios; integration passed 10/10; seeded stress passed
  2,000 operations; seeded soak passed 10,000 operations.
- Production-only Release configured and built. A standalone public-header consumer compiled and
  linked. `nm -C` found no matching test-hook symbols in the production archive.
- The requested 10 successful focused Racecheck repetitions and full sanitizer geometry matrix were
  not completed. No counts are inferred for them.

Exact commands and observed numerical values are in
[the Racecheck investigation](pass06-racecheck-investigation.md). The intended host→device ticket
publication and completion ordering, cooperative grid barriers, and buffer pin lifetime were
reviewed at source level. They do not explain the mismatch conclusively.

## Remaining risks

- A Racecheck-instrumented Runtime mapping command can produce an incorrect output while Racecheck
  reports no hazards.
- A prior monitored drain stall reached only one of two CTA exit checkpoints; its triggering control
  flow remains unknown.
- The mismatch and stall need separate, finer-grained reproduction before a production repair can
  be justified.
- The historical PASS 04 process was not present in this pass and its cause remains unknown per
  PASS 05's process investigation.

## Recommended PASS 07

Continue correctness isolation only: identify why a worker revisits the target index after one leader
selection, reproduce the moving first divergence, and capture the current monitor during a drain stall.
Do not begin scheduler optimization.
