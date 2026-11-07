# MAPPER PASS 05 race and hang audit

## Confirmed harness defects repaired

### Host test gate silently expired

- **Location:** `src/testing/runtime_test_hooks.cpp`, `checkpoint`.
- **Trigger:** A competing-thread test fails to release a gate within ten seconds.
- **Cause:** The checkpoint used `wait_for` but ignored its boolean result, then continued as if the
  required phase had been coordinated. This could turn a scheduling failure into misleading test
  execution.
- **Fix:** The checkpoint now clears its registration and throws a descriptive timeout exception.
  The deadline remains based on the monotonic condition-variable clock.
- **Regression coverage:** Existing host interleaving cases exercise checkpoint release; host-only
  build/verification is reported in PASS 05 results. A timed-out thread captures the thrown exception
  and is joined by the test case.
- **Limit:** This host gate does not establish CUDA completion; GPU completion is still observed by
  Runtime/CUDA APIs.

### Resident worker hold lacked scoped release on assertion failure

- **Location:** `tests/mapping/runtime_mapping_tests.cpp`, two-worker delayed completion case.
- **Trigger:** An assertion throws after the worker CTA reaches the injected hold but before the
  normal `release_resident_worker` call.
- **Cause:** The CUDA worker hold intentionally spins until its release flag is set, but this test
  path had no scope cleanup guard. Runtime destruction cannot safely infer that release or stream
  completion occurred.
- **Fix:** A local nonblocking-in-intent cleanup guard attempts to publish the worker release during
  stack unwinding. The normal path disarms it after explicit release. This release is not treated as
  proof of completion; the existing drain then confirms completion.
- **Regression coverage:** Existing multi-CTA mapping case verifies the wait timeout leaves the
  command executing and pinned, then verifies drain after release settles it. It passed in the
  full Debug/Release suites and 20 repeated Debug runs.
- **Limit:** If CUDA/API execution itself is stuck while holding Runtime's mutex, cleanup cannot
  safely preempt it; process supervision is the hard bound.

## Existing bounded waits and conservative behavior

The runtime uses steady-clock deadlines for activation (5 s), persistent command wait (30 s),
dispatcher drain (10 s), and test-hook arrival polling (caller-supplied, typically 5 s). CUDA
synchronization may itself block in the driver; no detached watchdog mutates Runtime state. Persistent
kernel command/exit/worker holds can spin indefinitely at device level if not released. Registered
GPU CTests now have finite process deadlines (60 s for smoke/raw mapping, 90 s for runtime mapping,
180 s for Runtime lifecycle/fault tests); timeout termination is containment, not clean GPU
retirement. Direct E2E and benchmark commands still need an external process deadline.

The dispatcher grid barriers remain unchanged. No production synchronization defect was reproduced
in this pass, and no production execution policy was modified. The PASS 04 long-running test process
was absent at this inspection, so its historical root cause cannot be established.

## Unresolved sanitizer-only result

Compute Sanitizer memcheck and synccheck completed with zero errors. Racecheck displayed zero
hazards but the instrumented Runtime mapping executable failed its CPU oracle twice: first at the
resident mapped SAXPY check, then in the two-worker multi-CTA check at index 32 (1.273438 observed,
3.453125 expected). The same focused executable passed 20 consecutive uninstrumented runs. The
failure is not explained by a racecheck diagnostic and is not treated as a confirmed production
race or as a passing sanitizer run. No production change was made without a reproducible
uninstrumented mechanism. Revisit this with a smaller isolated scenario and per-command output
checks.
