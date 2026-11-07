# MAPPER PASS 04 results

**Status: PARTIALLY QUALIFIED — source and environment audit complete; performance and optimization
qualification blocked by an already-contested GPU.** No changes were made to the dispatcher,
Runtime policy, ring protocol, or execution configuration.

## Revisions and workspace

- Starting revision: `57f04d784bafb70deb197a3876112c89b2cb2f60` on `main`.
- Ending source revision: unchanged at `57f04d784bafb70deb197a3876112c89b2cb2f60`; documentation
  changes are uncommitted.
- Existing uncommitted changes at start: CMake test decomposition, `docs/testing.md`, split GPU/E2E
  test sources and support, and deleted old refactoring documents. They were preserved.
- Hardware/toolchain: RTX 3070, SM 8.6, 46 SMs; driver 615.71.09; CUDA 13.4.3 / NVCC 13.4.92;
  GCC 15.2.0; CMake 4.2.3.
- GPU isolation: unavailable. At inspection, utilization was 100%; a pre-existing
  `cudmgkrnl_runtime_gpu_tests` process (PID 53561) used 186 MiB and 100% CPU after 3 h 47 min.
  The process was left untouched, as required.

## Work completed

- Inspected the PASS 03 cooperative dispatcher and Runtime completion wait path.
- Counted production grid rendezvous: one at startup, three per command iteration, an idle-loop
  decision rendezvous each poll, and collective exit rendezvous. The test build adds a hold barrier.
- Confirmed the dispatcher relies on `cudaLaunchCooperativeKernel` and rejects grids exceeding the
  occupancy-derived cooperative bound for the compiled kernel and device.
- Confirmed the leader selects one ticket at a time; work is partitioned by CTA/thread and stride;
  the grid completion rendezvous precedes release-publication of the ticket; Runtime acquire-observes
  completion and retains buffer pins until settlement.
- Confirmed `__nanosleep` and host `sleep_for` are backoff policies, not synchronization. The fixed
  50 us wait remains default; tight polling remains an opt-in benchmark comparison due CPU cost.
- Identified post-completion barrier fusion as an unproven experiment. No barriers or wait behavior
  were changed without isolated A/B and fault evidence.

## Performance and qualification

The unchanged PASS 03 Release benchmark was rerun once on the shared GPU. The 1/2/4/8 CTA SAXPY
medians were close to PASS 03; 16M elements measured 88.106/44.103/22.306/12.205 ms, and the
8,192-element batch rate was 28.4k/45.0k/51.2k/54.7k commands/s. Ordinary CUDA measured 2.752 ms
at 16M. The data is contested and low-sample; the 1M p95 ranged from 2.692 to 7.204 ms across CTA
counts. See [the performance report](pass04-performance.md) and its
[summary CSV](pass04-shared-summary.csv). The run did not test CTA counts above eight, the other two
operations, grid-barrier duration, or isolated CPU/power tradeoffs. No optimization was selected.

Fresh Debug and Release configurations built successfully with CUDA 13.4.92; the Release
`BUILD_TESTING=OFF` production-only configuration also built successfully. The host-only runtime
contract executable passed. `/usr/bin/ctest` reported no registered tests for that host executable,
so this is a direct executable run rather than a CTest pass. GPU CTest, E2E, stress, soak, and
Compute Sanitizer were not run because they would use the already-saturated device. Compute
Sanitizer is present in the CUDA 13.4 installation, but no sanitizer result is claimed. No code
changed, so no new numerical correctness or recovery result is claimed for PASS 04. The inspected
source still contains PASS 03 cooperative residency validation and delayed-worker coverage.

See [scheduling analysis](pass04-scheduling-analysis.md) for barriers and candidate fusion, and
[performance details](pass04-performance.md) for historical data and required rerun methodology.

## Changed files

- `docs/mapping/pass04-results.md` — this report.
- `docs/mapping/pass04-performance.md` — environment, historical baseline boundary, and unmeasured
  requirements.
- `docs/mapping/pass04-scheduling-analysis.md` — source-level synchronization audit and optimization
  decision.
- `docs/mapping/architecture.md` and `docs/mapping/execution-model.md` — links to the PASS 04 audit
  and qualification limits.

## Remaining limitations

- No clean GPU window was available, so the central PASS 04 performance gates remain open.
- No reusable per-sample CSV runner was added; the existing PASS 03 runner is hardcoded and should
  be parameterized before the next benchmark campaign.
- Grid rendezvous duration, idle polling rate, power impact, and multi-CTA scaling above eight remain
  unknown.
- Software fault tests do not establish behavior under physical CUDA driver failure.

## Recommended PASS 05

First secure an isolated GPU window without stopping unrelated processes. Extend the benchmark to
emit per-sample machine-readable data and sweep 1/2/4/8/16/32/46/64 plus the runtime-reported
cooperative occupancy bound. Reproduce PASS 03, then isolate the post-completion barrier-fusion
candidate with a no-op command and delayed-worker, ring-wrap, timeout, drain, and shutdown tests.
Keep the current scheduling protocol and default wait policy unless that controlled A/B proves a
meaningful benefit without tail-latency, fairness, or recovery regressions. Do not begin a dynamic
worker protocol until synchronization cost is measured.
