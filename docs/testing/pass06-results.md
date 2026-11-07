# MAPPER PASS 06 results

## Qualification

**PARTIALLY QUALIFIED.** The failure has a focused Runtime-path reproducer and the investigated
single-command mismatch is understood to be a large numerical divergence, not rounding noise. Its
root cause is unknown. The repeated instrumented run also exposed an intermittent drain stall. No
production fix is claimed, and Racecheck correctness is not qualified.

## Revision and files

Starting revision: `e2555eaa36993b639eec098219673e476df4f40b` (`main`). The ending revision is the
published PASS 06 commit reported in the delivery summary. PASS 06 changes add
`tests/mapping/racecheck_reproducer.cpp`,
register its focused CTest case, add this investigation/root-cause/results documentation, and update
`docs/testing.md` and `docs/mapping/execution-model.md`. Four pre-existing deletions under
`docs/refactoring/` are unrelated and remain excluded.

## Validation

- Fresh Debug and Release PASS 06 trees were configured for SM 8.6. The focused reproducer compiled
  in both configurations.
- Existing Runtime mapping integration test: Debug and Release uninstrumented passed; Racecheck
  reproduced a numerical mismatch in both.
- Focused Release case, two CTAs and 257 elements: isolated Racecheck passed once; Memcheck passed
  with zero errors; Synccheck passed with zero errors.
- Focused Debug and Release uninstrumented cases passed.
- A bounded Racecheck repeat was not stable: first attempt completed; second remained in drain until
  the 15-second outer deadline expired. The test-owned sanitizer process tree exited; no child
  process remained.
- The broad focused size/repeated-command Racecheck matrix exceeded its 180-second process bound.
- Full Debug CTest passed 8/8; full Release CTest passed 8/8.
- Public E2E correctness passed 5/5 scenarios; integration passed 10/10; seeded stress passed
  2,000 operations; seeded soak passed 10,000 operations.
- Production-only Release configured and built. A standalone public-header consumer compiled and
  linked. `nm -C` found no matching test-hook symbols in the production archive.
- The requested 10 successful focused Racecheck repetitions and sanitizer geometry matrix were not
  completed. No counts are inferred for them.

Exact commands and observed numerical values are in
[the Racecheck investigation](pass06-racecheck-investigation.md). The intended host→device ticket
publication and completion ordering, cooperative grid barriers, and buffer pin lifetime were
reviewed at source level. They do not explain the mismatch conclusively.

## Remaining risks

- A Racecheck-instrumented Runtime mapping command can produce an incorrect output while Racecheck
  reports no hazards.
- Instrumented cooperative-dispatcher drain did not complete in one bounded repetition; the cause
  is unknown.
- The mismatch and stall need separate, finer-grained reproduction before a production repair can
  be justified.
- The historical PASS 04 process was not present in this pass and its cause remains unknown per
  PASS 05's process investigation.

## Recommended PASS 07

Continue correctness isolation only: capture instrumented command payload/ticket observations and
cooperative dispatcher exit state, demonstrate the exact first divergence on demand, and distinguish
Runtime ordering defects from supported-tool limitations. Do not begin scheduler optimization.
