# MAPPER PASS 03 results

**Status: QUALIFIED for the bounded cooperative resident worker group on RTX 3070.** The default
remains one CTA. Multi-CTA execution requires cooperative-launch support and is restricted to the
built-in Independent-scope commands. No user grid synchronization is exposed.

## Revision and workspace

- Starting revision: `a559b8ccedddaace4e7a6766574b1b9ce96a0955` (`main`, MAPPER PASS 02).
- Ending state: implementation and documents are present in the working tree; they are not
  committed. Existing user test-decomposition changes and deleted refactoring notes were preserved.
- GPU/toolchain: GeForce RTX 3070, SM 8.6, driver 615.71.09 / CUDA UMD 13.4, NVCC 13.4.92,
  GCC 15.2.0, CMake 4.2.3.

## Implementation

The existing Runtime, bounded command ring, submission records, epochs, completion observation, and
buffer pins remain the only lifecycle authority. `RuntimeConfig::persistent_worker_ctas` selects a
bounded cooperative grid (1 through 1024 requested; one CTA by default). `begin_epoch()` uses the
existing ring and stream, checks cooperative-launch support, queries the occupancy limit for the
dispatcher, rejects an excessive grid, and launches with `cudaLaunchCooperativeKernel`. There is no
second scheduler, dispatcher, command ring, stream, or buffer registry.

The grid leader selects one ring ticket at a time and publishes a dispatch decision. A cooperative
grid rendezvous makes that decision visible to all CTAs. CTA `(b,t)` processes logical indexes
`b*128 + t + k*(gridDim.x*128)`. All CTAs read the same ticket and command slot. A grid barrier
after the independent work waits for every output store; only then does the leader release-publish
completion. A second grid barrier prevents the next command from starting early. Ring-slot reuse
therefore remains behind the same completion ticket observed by Runtime.

Drain closes epoch admission before publishing stop. The leader drains all tickets already
published, then every CTA exits collectively. Runtime still waits for stream retirement before
releasing the mapped ring. Timeout and query fault injection retains references and ring storage;
recovery only settles after the delayed worker is released and stream synchronization confirms
completion/exit.

The internal ring layout changed. The 48-byte, 8-byte-aligned `DeviceCommand` is unchanged. The
ring adds idle-backoff, dispatch-ticket, and dispatch-exit words. Production command-array offset
is 32 bytes and ring size is 49,216 bytes. Test builds add four worker-delay controls; their command
array offset is 72 bytes and ring size is 49,280 bytes. The previous PASS 02 offsets were 24 bytes
(production) and 48 bytes (test), with a 49,216-byte ring in both. Compile-time layout assertions
check both host/device variants. This is a private protocol revision, not ABI preservation.

`RuntimeConfig::persistent_idle_sleep_cycles` configures a bounded device idle delay (default 1000,
maximum 1,048,576, zero disables it). `RuntimeConfig::WaitPolicy` adds opt-in Adaptive host
completion observation. It performs 64 unsuccessful observations before exponentially increasing
the sleep from 1 microsecond to at most 50 microseconds. `FixedSleep50us` remains the default.
`DispatcherStats` reports wait poll count and requested/observed sleep totals.

## Correctness and recovery evidence

The Runtime mapping GPU test physically ran CTA counts 1, 2, 4, and 8 on the RTX 3070. It compares
AddFloat, SAXPY, and clamped affine results against CPU oracles over 17 mixed-order lengths from 1
through 1,048,576 elements, including sub-warp, partial CTA, and multi-CTA sizes. It submits 51
alternating commands per configuration, wrapping the 16-slot ring and bounded submission records.
Each configuration runs two sequential epochs and checks one persistent launch per epoch. The same
Runtime test holds CTA 1 after its output work but before collective completion; while held, status
remains Executing, the epoch completion count does not advance, a wait timeout leaves work
unsettled, and buffer release is rejected. An injected drain timeout retains the ring; after release,
recovery confirms completion and retires the grid. A request for 1024 CTAs is explicitly rejected
on this device; zero CTAs fail at Runtime validation. No fallback changes worker count.

Fault-injection tests characterize startup, command hold, wait timeout, drain timeout, query fault,
recovery retry, and shutdown behavior. These are software-injected failures; no physical driver
failure was induced. `compute-sanitizer` is not installed here, so racecheck/synccheck were not run.

Fresh Debug and Release configurations each built and passed CTest 6/6. The production-only Release
build (`BUILD_TESTING=OFF`) passed. E2E correctness passed 5/5, integration 10/10, seeded stress
passed 1/1 at 2,000 operations, and soak passed 1/1 at 10,000 operations. A standalone public
consumer compiled and linked the production archive, then ran ordinary and 2-CTA resident SAXPY
through opaque Runtime handles. `nm -C` found no test-hook or worker-fault symbols in the production
archive. `git diff --check` passed.

## Synchronization and waiting conclusions

The host/device system-scope ticket atomics and cooperative grid barriers are correctness
mechanisms. Runtime mutex serialization protects host records and ring lifetime. CUDA stream sync
is still required to confirm dispatcher exit. The Runtime's `sleep_for(50us)` and device
`__nanosleep` are waiting/backoff policies only; neither is a fence.

Repeated release measurements found the Runtime fixed 50us wait at about 0.103 ms median, with
approximately 2 microseconds process CPU time. The kernel's one failed observation usually requests
50 microseconds but observed sleep was about 102 microseconds. Tight status polling reached about
6.5 microseconds median with approximately 6.5 microseconds CPU time and 436–471 polls. Requested
1/5/10 microsecond OS sleeps were observed as roughly 53/57/62 microseconds. Runtime adaptive mode
reduced median latency to about 11–63 microseconds depending on whether its spin phase reached the
first sleep, but used about 11 microseconds process CPU time. It is opt-in because the latency gain
costs more host CPU and its median is bimodal. No silent policy or backend selection occurs.

With tight host observation, the 0/100/1000/10000-cycle device sleep sweep had similar medians near
7 microseconds; 10000 cycles showed worse upper-tail samples. Idle power could not be attributed to
the dispatcher because another compute process continuously occupied the GPU. The existing 1000
cycle device backoff remains default. CUDA events ordered after this still-running kernel cannot
provide per-command completion; the ticket remains the sole command completion authority.

## Performance and limits

The Release benchmark ran two full repeated sweeps with preallocated SAXPY buffers. At 1,048,576
elements, medians were 4.91 ms (1 CTA), 3.59 ms (2), 0.705 ms (4), and 0.409 ms (8), versus 2.288
ms ordinary CUDA. At 16,777,216, medians were 88.5, 44.2, 22.4, and 12.2 ms respectively, versus
2.75 ms ordinary CUDA. The 8-CTA path delivered about 16.5 logical GB/s at that size. Eight CTAs
did not consistently improve the 8,192-element batch rate over four CTAs. These host-observed
measurements include Runtime admission and completion observation; they are not CUDA-event kernel
times. The external 100%-GPU process produced scheduling outliers, especially in p95/p99. Full
methodology and tables are in [PASS 03 performance](pass03-performance.md).

Only Independent-scope built-in operations are supported. The internal scheduling grid barriers do
not create a user grid barrier or logical block barrier. BlockContext, shared-memory virtualization,
arbitrary kernels, user grid synchronization, and arbitrary atomic semantics remain unsupported.
Cooperative launch and occupancy limits are validated for the actual compiled dispatcher; no claim
is made about arbitrary resource-heavy kernels or every CUDA device.

## Changed files

- Public configuration/metrics: `include/cudmgkrnl/runtime.hpp`.
- Runtime policy, occupancy-launched workers, and wait accounting: `src/runtime/runtime.cpp`.
- Device cooperative dispatcher and host/device ring layout: `src/cuda/persistent_dispatcher.cu`,
  `src/cuda/persistent_dispatcher.hpp`.
- Test-only delayed-worker hooks: `src/testing/runtime_test_hooks.hpp` and the guarded declarations
  in `runtime.hpp`/implementation in `runtime.cpp`.
- Runtime integration correctness: `tests/mapping/runtime_mapping_test_main.cpp` and
  `tests/mapping/runtime_mapping_tests.cpp`.
- Reproducible benchmark: `tests/mapping/pass03_benchmark.cpp`, registered in `CMakeLists.txt`.
- Documentation: `README.md`, `docs/architecture.md`, `docs/testing.md`,
  `docs/mapping/architecture.md`,
  `docs/mapping/execution-model.md`, this report, [synchronization audit](pass03-synchronization-audit.md),
  and [performance report](pass03-performance.md).

## Recommended MAPPER PASS 04

Capture per-sample CSV and repeat the worker/host-policy matrix on an otherwise idle GPU. Attribute
device power to a controlled process, measure multi-thread host fairness, and add optional
CUDA-event timing around finite comparison kernels. Keep cooperative occupancy validation, Runtime
authority, and the single-CTA default until those measurements justify a stable configuration.
