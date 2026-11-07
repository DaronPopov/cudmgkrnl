# MAPPER PASS 03 performance observations

## Environment and method

- NVIDIA GeForce RTX 3070, SM 8.6, 46 SMs.
- NVIDIA driver 615.71.09, CUDA UMD 13.4, NVCC 13.4.92.
- GCC 15.2.0, CMake 4.2.3, Release build, CUDA architecture 86.
- The GPU was shared with an already-running compute process from
  `/tmp/cudmgkrnl-mapper-pass01/cudmgkrnl_runtime_gpu_tests`; `nvidia-smi` reported 100% GPU
  utilization and roughly 575 MiB total device memory during measurements. Host desktop and other
  process scheduling introduced occasional ~2.3 ms outliers. Results describe this machine under
  that load and should not be treated as isolated-device peak throughput.
- The benchmark preallocates and uploads buffers before timing. It warms each size for three
  commands, takes 12 timed samples, and repeats the entire release benchmark twice. Admission time
  is host call duration for `Runtime::submit`; completion latency runs from before submission
  through `Runtime::wait`. Correctness readback and CPU checking happen after the timed sweep.
- Ordinary and resident paths use the same SAXPY body, buffer sizes, and 128-thread logical geometry.
  Resident CTA counts are 1, 2, 4, and 8, with 128 threads per CTA. Logical traffic is reported as
  12 bytes per element; it is a logical byte rate, not measured DRAM traffic.
- The batch comparison uses 8 rounds of 32 commands at 8,192 elements, submitting each batch
  before waiting on its handles. Runtime admission capacity is 32. This complements the per-command
  latency sweep, which waits after each submission.

PASS 02's Release benchmark measured one-CTA resident SAXPY at 128 elements with a 0.102582 ms
submit-to-completion median. This PASS's 1-CTA result repeated at approximately 0.1026 ms, preserving
the previous latency baseline. PASS 02 batch throughput (42,687 commands/s) used batches of eight;
the PASS 03 batch sweep uses batches of 32 and is not a directly comparable throughput baseline.

## Ordinary versus resident execution

Numbers below are median submit-to-completion milliseconds across two release runs. Admission
medians were generally 0.0017–0.0034 ms for ordinary CUDA and 0.00016–0.0024 ms for resident
dispatch, depending on work size and host scheduling.

| Elements | Ordinary CUDA | 1 CTA | 2 CTAs | 4 CTAs | 8 CTAs |
|---:|---:|---:|---:|---:|---:|
| 128 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 8,192 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 65,536 | 2.253 | 0.103 | 0.103 | 0.103 | 0.103 |
| 262,144 | 2.256 | 0.340 | 0.205 | 0.103 | 0.103 |
| 1,048,576 | 2.288 | 4.913 | 3.591 | 0.705 | 0.409 |
| 4,194,304 | 2.381 | 22.385 | 10.345 | 5.062 | 3.693 |
| 16,777,216 | 2.751 | 88.499 | 44.203 | 22.398 | 12.205 |

The resident one-CTA path becomes compute-bound for larger arrays. At 16,777,216 elements, the
multi-CTA path scales from 88.5 ms at one CTA to 12.2 ms at eight CTAs (about 7.3x). Eight CTAs
reach about 16.5 logical GB/s on this SAXPY workload. Ordinary CUDA remains faster at 4,194,304
and 16,777,216 elements in this environment: its medians were 2.38 and 2.75 ms. The ordinary
figures include stream synchronization and reflect unusually low ~2.25 ms host completion cost on
this machine; they are not kernel-only timings. Multi-CTA resident execution wins the measured
one-million-element case, but no broad backend speedup is claimed.

The 12-sample p95/p99 values were unstable when the external process descheduled this test. For
example, the eight-CTA 1M-element p50 stayed near 0.409 ms while p95 ranged around 2.6–2.7 ms.
Four-CTA and eight-CTA results at large sizes repeated closely across the two runs. Single-CTA
large-array medians also repeated, while the 262k case was more variable. This evidence is enough to
show scaling and identify limits, not to establish an isolated-GPU tuning optimum.

Batch throughput for 8,192 elements (32 commands x 8 batches) across the two runs:

| Backend | Commands/s range |
|---|---:|
| Ordinary CUDA | 13,487–13,885 |
| Resident, 1 CTA | 28,119–28,455 |
| Resident, 2 CTAs | 30,470–32,875 |
| Resident, 4 CTAs | 48,285–53,071 |
| Resident, 8 CTAs | 34,216–54,623 |

Every worker sweep reported one dispatcher launch and 406 published/completed tickets. Eight CTAs
did not consistently improve batch throughput over four CTAs. More workers add grid rendezvous and
resident resource cost; throughput must be selected per workload rather than from CTA count alone.

## Host completion observation

Each host policy ran 50 measured 128-element commands after five warmups. Percentiles below are
representative of repeated release runs; tight polling and the Runtime adaptive policy include
process CPU time measured with `CLOCK_PROCESS_CPUTIME_ID`.

| Policy | p50 latency | p95 typical | CPU time p50 | Poll / requested / observed sleep |
|---|---:|---:|---:|---|
| Runtime fixed 50 us | 0.1026–0.1027 ms | 0.103–0.111 ms | 0.0020–0.0021 ms | 1 poll; 50 us requested; ~102 us observed |
| Tight status polling | 0.00649–0.00652 ms | 0.010–0.011 ms | 0.00650 ms | 436–471 polls; no sleep |
| Status + 1 us sleep | 0.05327–0.05331 ms | ~0.054 ms | 0.00166–0.00172 ms | 1 poll; 1 us requested; ~53 us observed |
| Status + 5 us sleep | 0.05727–0.05735 ms | ~0.058 ms | 0.00171–0.00176 ms | 1 poll; 5 us requested; ~57 us observed |
| Status + 10 us sleep | ~0.06229 ms | ~0.063 ms | ~0.0017 ms | 1 poll; 10 us requested; ~62 us observed |
| Status + 50 us sleep | 0.1022–0.1024 ms | ~0.103 ms | 0.00167–0.00179 ms | 1 poll; 50 us requested; ~102 us observed |
| Status adaptive, 64 polls then 1/2 us backoff | 0.0551–0.0553 ms | ~0.056 ms | 0.0025–0.0026 ms | 65 polls; 2 us requested; ~54 us observed |
| Runtime adaptive, 64 polls then backoff | 0.0112–0.0630 ms | ~0.063 ms | ~0.0109–0.0114 ms | 56–65 polls; 0–1 us requested; 0–53 us observed |

The fixed production wait is a backoff, not a correctness mechanism. In this workload, tight polling
used approximately one host core for about 6.5 us to save around 96 us relative to the legacy
median. Runtime adaptive polling reduced the common fixed-wait latency, but its measured p50 split
between a ~11 us no-sleep completion and ~62 us when it reached its first OS sleep; it used about
11 us process CPU per command. This is a visible latency/CPU tradeoff, so the Runtime offers
`RuntimeConfig::WaitPolicy::Adaptive` as opt-in. `FixedSleep50us` remains the default for lower
host CPU consumption and predictable fairness. No automatic policy switching occurs.

`cudaStreamQuery()` in Runtime's wait loop does not observe a command ticket; the system-scope
`completed` atomic does. The query may report asynchronous CUDA errors, so it remains in the
implemented path. A CUDA event recorded after the persistent kernel cannot signal individual
commands while that kernel remains resident; it becomes ready only after dispatcher retirement.
No event path or second completion authority was added.

## Device idle wait

The same bounded test swept `__nanosleep` settings 0, 100, 1000, and 10000 cycles with 128-element
commands and tight host observation. Across two final runs the median latencies clustered around
7 microseconds for all four settings. Longer sleep increased some p95/p99 samples, but did not
produce a consistent median improvement or reduction in measured host CPU (the host policy was
tight in all cases). GPU power cannot be attributed to this process because the GPU was continuously
busy with another process; no isolated idle-power claim is made. Keep the existing 1000-cycle
default as a modest device polling backoff. Zero and alternate values remain available for
measurement through `RuntimeConfig::persistent_idle_sleep_cycles`.

## Interpretation and next measurements

- Cooperative CTA counts of 1/2/4/8 all passed physical correctness and were admitted on the RTX
  3070. The API rejects a requested 1024-CTA grid rather than reducing it silently.
- Multi-CTA work improves large resident workloads, but does not beat ordinary CUDA at the largest
  measured sizes. The resident grid remains explicitly experimental and defaults to one CTA.
- Host latency tails are dominated by OS/GPU scheduling in this shared environment. The checked-in
  benchmark prints aggregate percentiles and can be rerun with stdout capture; it does not yet emit
  a per-sample CSV.
- `nvidia-smi` power/utilization snapshots are system-wide and cannot isolate Runtime energy cost.
- `compute-sanitizer` is not installed in this environment. Debug/Release GPU correctness and
  delayed-worker tests pass, but no racecheck/synccheck evidence is claimed.
- PASS 04 should capture per-sample CSV on an idle GPU, measure idle power with process attribution,
  compare CTA counts over a wider sustained workload, and isolate kernel execution time with CUDA
  events in a finite-launch comparison. Events after the resident dispatcher remain unsuitable for
  per-command timing.
