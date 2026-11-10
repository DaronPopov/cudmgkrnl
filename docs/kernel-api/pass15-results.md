# PASS 15 — EBU Concurrent Engine Results

## Outcome

PASS 15 documents the source-derived ownership map and the EBU concurrent-engine decision in
[`pass15-ebu-concurrent-engine-design.md`](pass15-ebu-concurrent-engine-design.md). It adds a
host-only, fixed-capacity generation slot primitive with packed atomic admission/close/refcount
state and move-only claims. No Runtime buffer, submission, epoch, CUDA execution, or device ring
authority was migrated. No performance improvement is claimed.

## Repository baseline and preserved state

- Starting branch: `main`; starting HEAD: `0c8e9d09d2610a9c5d7107b96a1c87142668e7f0`.
- Remote: `origin/main` at baseline. The starting worktree had 36 unstaged deletions under
  `docs/mapping/` and `docs/testing/`. Those deletions were not restored, staged, or included in the
  PASS 15 commit.
- PASS 14 audit/results and architecture docs were read and checked against current source.
- The existing Debug cache referred to absent `/home/daron/persistocuda`; it could not be used.
  Existing Release was regenerated from this checkout and its pre-change CTest baseline passed
  31/31. CUDA device was an RTX 3070; desktop clients remained active.
- Fresh Debug and Release build trees were configured with GNU C++ 15.2, CUDA 13.4.92, C++20,
  CUDA architecture 86, and testing enabled.

## Implemented primitive

Files: `src/execution/generation_slots.hpp`, `src/execution/generation_slots.cpp`, and
`tests/host/generation_slots_tests.cpp`; CMake registers `cudmgkrnl_generation_slots_host_tests`.
The slot control word is 32-bit generation, live bit, closing bit, and 30-bit outstanding claim
count. Compare/exchange on the whole word makes claim admission atomic against close. Final claim
release advances the generation and makes the slot reusable; generation maximum permanently retires
it. Claim objects are move-only and retain stable shared slot storage through table teardown.

The primitive deliberately does not own a payload or prove CUDA completion. Callers must keep it
separate from actual resource reclamation until GPU claims, observation lifetime, and a single
retirement authority are integrated and tested. Concurrent calls during destruction of the table
object itself remain unsupported.

Deterministic host coverage includes concurrent claims on a live slot; barrier-controlled acquire
racing close; no new claims after close; close with outstanding claims; final claim release; stale
identity after reuse; double close; capacity exhaustion; forced generation exhaustion; forced claim
count exhaustion; concurrent allocation/reclamation; and claim storage lifetime across teardown.
The tests force both a reduced generation ceiling and the exact `UINT32_MAX` no-wrap case. They use
explicit checks in Debug and Release, without relying on `assert` being enabled.

## Validation

| Check | Result |
|---|---|
| Pre-change Release CTest baseline | Passed 31/31 |
| Fresh Debug full build | Passed |
| Fresh Debug CTest | Passed 32/32 on the final test revision, including GPU integration and configured Compute Sanitizer Memcheck/Racecheck/Synccheck targets |
| Fresh Release full build | Passed |
| Fresh Release CTest | Passed 32/32 on the final test revision, including GPU integration and configured Compute Sanitizer Memcheck/Racecheck/Synccheck targets |
| Standalone host primitive ThreadSanitizer | Passed on the final test revision; no report |
| Physical GPU availability | RTX 3070 present; the full Debug and Release suites ran physical GPU cases |
| Runtime concurrency benchmark | Not rerun; no runtime path was integrated |

The final barrier-race and exact generation-maximum test revision was included in both full-suite
runs.

## Migration plan for PASS 16

Do not replace the buffer registry or submission-record vector wholesale. First establish stable
submission observation lifetime and immutable terminal snapshots for one status-read path while the
existing Runtime mutex remains the CUDA and final-retirement authority. Add deterministic tests for
status versus wait/reuse, admission gate close versus producer claim, and shutdown versus claim
release. Then consider moving only ordinary admission to a bounded producer queue, preserving one
stream and one execution authority. A queue reservation gap and producer failure protocol must be
settled before integration. Rerun the PASS 14 wait/status, wait/submit, wait/drain and 1/2/4 waiter
matrix with whole-call and host/device boundaries separated.

## Remaining risks

- Runtime-wide concurrent admission, submission observation, record reuse, epoch close, and shutdown
  still serialize on `Impl::mutex`.
- The primitive's 64-bit CAS progress depends on the platform; no lock-free guarantee is made.
- Host claim count does not establish GPU settlement or compatible simultaneous access.
- A bounded MPSC queue still needs exact cancellation, capacity, sequence exhaustion, producer
  failure, and shutdown-watermark semantics.
- PASS 14 workload-specific latency numbers do not imply a universal replacement win. No new
  performance evidence exists because production synchronization did not change.
