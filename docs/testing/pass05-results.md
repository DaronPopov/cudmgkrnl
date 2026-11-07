# MAPPER PASS 05 results

**Status: PARTIALLY QUALIFIED.** Source-level test-harness repairs, full Debug/Release GPU suites,
and bounded repeat runs completed. Racecheck-instrumented Runtime mapping still has an unresolved
functional failure, so sanitizer qualification remains open.

## Revisions and environment

- Starting revision: `ca967d16366ac2ce3848a2bcab9318cf4db88afe` (`main`).
- Starting tree contained pre-existing decomposed tests/CMake/testing-doc edits, six deleted
  refactoring documents/source, and untracked split test sources. Those changes were left intact
  and excluded from this pass's commit unless explicitly described as a PASS 05 hunk.
- Hardware: NVIDIA GeForce RTX 3070, SM 8.6; driver 615.71.09; CUDA 13.4.92; GCC 15.2.0; CMake
  4.2.3. NVCC exists at `/usr/local/cuda-13.4/bin/nvcc` but is not on `PATH`.
- Initial GPU state: 57% utilization and 611 MiB used; Zed and Chrome GPU process visible. No
  matching cudmgkrnl test/benchmark process was present. After utilization fell to 12% with only
  desktop graphics clients listed, bounded GPU validation proceeded. A later snapshot showed 42%
  utilization and 499 MiB, still with no cudmgkrnl process.

## Changes

- Test gate timeout now fails explicitly rather than silently advancing after ten seconds.
- Multi-CTA test now attempts to release the injected resident worker hold on exceptional exit;
  normal Runtime drain still establishes completion.
- Registered Runtime lifecycle/fault CTest and CUDA smoke now have finite 180 s and 60 s process
  deadlines respectively. Existing mapping CTests retain 60 s/90 s bounds and the shared resource
  lock. `CUDMGKRNL_TEST_TIMEOUT_SCALE` provides a positive integer multiplier for slower hardware.
- Added a host-only gate acknowledgment/timeout test and phase-start/pass diagnostics to the GPU
  runner entry points. Added a PASS 05 process investigation, test inventory, and race audit.
  Updated testing and architecture overview with bounded-test and GPU ownership limits.
- No production scheduler, dispatcher barrier, Runtime resource policy, or ring protocol change.

## Validation

- Fresh Debug and Release configurations (CUDA 13.4.92, SM 8.6) built successfully.
- Host-only CTest: Debug 2/2 and Release 2/2 (`runtime_host`, `test_support_host`).
- Full CTest: Debug 7/7 and Release 7/7, serially. The GPU tests, smoke, and E2E smoke all passed.
- Public E2E: correctness 5/5; integration 10/10; seeded stress 2,000 operations passed; soak
  10,000 operations passed. Each command had an external process deadline.
- Repeat qualification: 20/20 Runtime mapping executions passed (multi-CTA and mixed mapped
  operations; 0.51–0.69 s, median approximately 0.52 s). 20/20 Runtime lifecycle/fault executions
  passed (fault/recovery and ring-wrap coverage; 0.28–0.46 s, median approximately 0.30 s).
  No timeout occurred. No test process survivor was found after the runs.
- Production-only Release build (`BUILD_TESTING=OFF`) passed. Public smoke consumer compiled and
  linked. The production archive contained no runtime test-hook symbols.
- Compute Sanitizer memcheck passed with zero errors. Synccheck passed with zero errors.
- Racecheck reported zero displayed hazards, but its instrumented application failed the Runtime
  mapping CPU oracle: one run failed `resident mapped SAXPY differs from CPU oracle`; a second
  failed at worker count 2, index 32 (got 1.273438, expected 3.453125). This did not reproduce in
  the 20 uninstrumented repetitions, but remains an unresolved sanitizer-only functional failure;
  racecheck is not claimed as passed.
- Host ASan/TSan were not run. No separate downstream consumer project was created; the public
  smoke target was built in the production-only configuration.

## Remaining limits

- The old PASS 04 process no longer existed; its cause and progress cannot be established.
- Device-side test holds do not self-expire. Process deadlines contain a stuck test process but do
  not prove graceful CUDA stream retirement.
- CTest resource locks do not coordinate manual runs or unrelated processes/build trees.
- Racecheck-instrumented mapped execution remains unresolved despite zero reported hazards; further
  investigation is needed before treating the sanitizer lane as clean.
- Repetition was bounded to Runtime mapping and Runtime lifecycle/fault CTest targets; other GPU
  suites were run once in full Debug/Release CTest.
