# MAPPER PASS 08 results

## Qualification

**QUALIFIED on the tested RTX 3070 / CUDA 13.4.92 setup for the bounded configurations and
campaigns recorded here.** No production changes were needed. PASS 07's empty-decision acknowledgment
remains intact. The result is finite device evidence, not proof for all devices, schedules, or
unmeasured sanitizer/size combinations.

The machine-readable campaign table is
[pass08-stress-results.csv](pass08-stress-results.csv). Historical PASS 07 data remains in its own
reports; all campaign counts below are fresh PASS 08 runs.

## Revision and environment

- Starting revision: `99292af17be5c2b78331510c9d62278bcdd02cad`, branch `main`.
- GPU: NVIDIA GeForce RTX 3070, SM 8.6, 46 SMs.
- Driver: 615.71.09.
- CUDA Toolkit: 13.4.92; Compute Sanitizer: 2026.3.0.0.
- Fresh Debug, Release, and production-only Release build trees used CUDA architecture 86.
- PASS 07's four pre-existing deleted files under `docs/refactoring/` were preserved and excluded.

## Changes

- Expanded the Runtime mapped-operation matrix to the 34 requested logical sizes and 1/2/4/8 CTAs.
- Added occupancy-validated 16/32/46/64 CTA candidates; all four were accepted on this GPU and
  passed a 257-element SAXPY oracle and retirement check.
- Added deterministic two-CTA idle/active transitions with immediate work, delayed first work,
  batches of four, seeded 1–4 ms gaps, and a 100 ms final idle period.
- Added 10,000 ordered same-buffer SAXPY commands through the 16-slot configured ring, CPU
  recurrence validation, exact completion accounting, and stale submission handle rejection.
- Added 100 sequential mapped epochs, alternating empty and one-command epochs on reused buffers.
- Added the PASS 08 matrix, methodology, results, and machine-readable CSV; updated testing and
  execution-model guides.
- No production source, public API, dispatcher protocol, default CTA count, wait policy, idle
  backoff, mapped operation set, or ownership rule changed.

## Validation results

- Ordinary PASS 07 baseline: 2 CTAs, 128 threads, 257 elements, target index 32, SAXPY alpha 0.5;
  full CPU oracle, selected worker exactly once, ticket/scalar/pointer agreement, and both CTAs
  retired. Passed before the new matrix.
- Focused PASS 07 Racecheck: **20/20** runs passed; zero hazards, application failures, and
  process timeouts.
- Idle/active mapping suite: **20/20** consecutive Release runs passed.
- Repeated-epoch mapping suite: **20/20** consecutive Release runs passed; each run exercised 100
  epochs.
- Drain/retirement lifecycle suite: **10/10** consecutive Release runs passed.
- Logical matrix: all 34 sizes passed with 1/2/4/8 CTAs; AddFloat, SAXPY, and clamped affine used
  independent CPU references. Candidate 16/32/46/64 CTA runs passed for 257 elements.
- Ring stress: 10,000/10,000 commands completed, no outstanding work remained, and final output
  matched the CPU recurrence. The configured ring capacity was 16, so this exercised 625 wraps.
- Epoch stress: 100/100 epochs retired with 50 accepted mapped commands and exact cumulative
  launch/completion counts.
- Runtime mapping regression and `--stress` modes each passed once under Racecheck, Memcheck, and
  Synccheck. Application assertions passed; Racecheck reported zero hazards; Memcheck and
  Synccheck reported zero errors. Regression covers mixed operations, idle transitions, candidate
  CTAs, and worker-hold fault tests; stress covers ring reuse and repeated epochs.
- Debug CTest: **8/8**; Release CTest: **8/8**.
- E2E correctness: **5/5**; integration: **10/10**; seeded stress: **2,000/2,000 operations**;
  seeded soak: **10,000/10,000 operations**.
- Fresh production-only Release build passed. A standalone public-header consumer compiled, linked,
  and ran. The production archive had no `cudmgkrnl::testing`, `Fault::`, or `TestHook` symbols.
- No process timeout or sanitizer failure occurred. GPU application processes exited after each run.

## Limits and remaining risks

- Detailed per-worker records remain bounded to eight CTAs. The 16/32/46/64 CTA cases establish
  output, command completion, and retirement for the tested command; they do not provide per-index
  physical-writer traces for those grids.
- Sanitizers ran the broad Runtime mapping suite, not every CTA-by-size Cartesian combination.
  The full 34-size matrix was run uninstrumented in both build types.
- The E2E seeded stress/soak model includes public lifecycle and ordinary/persistent Runtime
  operations; it does not prescribe an OS-thread scheduling order.
- Qualification does not claim coverage for other GPU models, driver versions, all possible CUDA
  schedules, or ticket exhaustion.

The source-level protocol and the PASS 07 empty-ticket acknowledgment are unchanged. No reproduced
production defect was found, so no synchronization repair was made.
