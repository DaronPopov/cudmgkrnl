# MAPPER PASS 07 results

## Qualification

**QUALIFIED for the identified idle-decision generation-reuse defect and tested RTX 3070 setup.**
The source-level defect was repaired, the previous focused Racecheck configuration passed 20/20
bounded repetitions, and the separate completion/retirement states were checked. This is finite
qualification, not a proof that all CUDA schedules or devices are race-free.

## Revision and environment

Starting revision: `e5f0cb9407c3038aea5b75bea572de03418d21c5`, branch `main`. Hardware/toolchain:
RTX 3070 SM 8.6, driver 615.71.09, CUDA 13.4.92, Compute Sanitizer 2026.3.0.0. No unrelated CUDA
compute process was present before or after testing.

## Changes

- Added an empty-ticket reader acknowledgment rendezvous and snapshots dispatch metadata once.
- Expanded test-only per-worker observations to up to eight CTAs; records include command identity,
  exact alpha bits, pointers, input/output bits, hit sequence, execution phase, dispatch iteration,
  logical-loop iteration, and logical index.
- Added bounded per-CTA phase, ticket, consumed-ticket, and iteration records with a sequence
  counter so inconsistent live snapshots are rejected.
- The focused reproducer now fails unless the selected physical worker recorded that logical index
  exactly once at the expected logical-loop iteration and every resident CTA recorded ticket 1 as
  consumed before retirement.
- Added the four PASS 07 investigation/invariant reports and updated testing and mapping execution
  documentation.
- No public API, mapped operation, scheduling policy, ring shape, or buffer-lifetime rule changed.

## Validation

- Debug build and Release build: passed after the changes.
- Debug CTest: 8/8 passed. Release CTest: 8/8 passed.
- Ordinary focused boundary cases: 28/28 passed across 1, 2, 4, and 8 CTAs and sizes 31, 32, 33,
  128, 129, 256, and 257.
- Focused two-CTA 257-element Racecheck: 20/20 passed, zero numerical failures, zero process
  timeouts, and zero reported hazards. Both CTA records reached retired phase in completed runs.
- One-, four-, and eight-CTA 257-element Racecheck and two-CTA mixed-command Racecheck passed with
  zero reported hazards.
- Focused Memcheck and Synccheck: passed with zero errors.
- E2E correctness: 5/5; integration: 10/10; seeded stress: 2,000 operations passed; seeded soak:
  10,000 operations passed.
- Fresh production-only Release build and standalone public consumer compile/link passed. The
  production archive contained no `cudmgkrnl::testing`, `Fault::`, or `TestHook` symbols.

## Remaining limits

- The pre-fix first-divergence element moved between attempts. One pre-fix failing run's selected
  worker index was 32 while its first output mismatch was 96, so that run did not capture the
  physical writer for index 96. The independent numerical result was exactly the twice-applied
  SAXPY value, and the protocol-level empty-decision gap was independently identified.
- The optional minimal Runtime-free cooperative Racecheck reproducer was not run; no sanitizer
  incompatibility is claimed.
- The result covers the tested 1/2/4/8 CTA geometries and finite repetition set on the stated GPU.

## Recommended PASS 08

Keep correctness checks in place while expanding other boundary and multi-epoch stress coverage.
Do not treat these finite Racecheck repetitions as a substitute for future sanitizer and hardware
matrix runs.
