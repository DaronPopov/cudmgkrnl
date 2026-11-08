# PASS 09 diagnostic timing methodology

## Timing domains and limits

Host timings use `std::chrono::steady_clock`: submit-call duration, submit-to-`wait()` return, bounded-run throughput, and separately timed epoch activation/drain. Device timestamps use inline PTX `mov.u64 ..., %globaltimer` in the same leader lane on the same persistent dispatcher execution. They are subtracted only from one another; no host/GPU clock correlation is attempted. NVIDIA documents [%globaltimer in the PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-globaltimer-globaltimer-lo-globaltimer-hi) as a target-specific global nanosecond timer. This harness targets sm_86 / RTX 3070; the mechanism is architecture/toolchain-specific and is not a portability claim. [`clock64()` in the CUDA C++ guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#time-function) was excluded because its counter is SM-local and samples across SMs cannot safely be subtracted.

On this GPU the probe observed same-lane consecutive timer reads with 99,693/100,000 zero deltas and minimum nonzero delta 1,024 ns. Thus values are quantized at roughly 1.024 us despite the nominal nanosecond unit. Microsecond-scale intervals are only coarse buckets, and sub-microsecond component rankings are not justified. The timer read pair's mean delta is not a resolution estimate.

## Harness

`attribution_benchmark` accepts `minimal`, `arithmetic`, `memory`, and `multi8` developer-authored Independent bodies, identical for ordinary and resident execution. Geometry is mapped with logical tile 128. It accepts `--mode`, `--n`, `--depth` (1..1024), `--ctas`, `--iterations`, `--warmup`, `--repetitions`, `--arithmetic-rounds`, `--idle-gap-us`, fixed/adaptive wait, diagnostic enablement, and JSON output path. Buffers are allocated and initialized before timing. Each timed submission is explicitly waited; correctness is checked against a CPU oracle after timing. Throughput counts confirmed completions over each repeated run. The result schema is `cudmgkrnl.kernel_api.diagnostic.v1`.

The present checked-in paired matrix used Release, 30 measured submissions per repetition, 5 warmups and 5 repetitions, fixed wait, no artificial idle gap, with five paired configurations: tiny depth 1 and 8, arithmetic n=4096 depth 8, memory n=1,048,576 depth 8, and eight-buffer n=4096 depth 64/4 CTAs. Both diagnostic-disabled and enabled variants are included. Additional diagnostic-off runs compare resident CTA counts 1/2/4 at tiny depth 8, and fixed/adaptive wait at tiny depth 1 and 8. `ring reuse` was separately exercised at 1,100 commands and depth 64. Bounded-run throughput includes the host harness's batch/handle bookkeeping, which is common to both execution regimes; admission and submit-to-wait metrics are reported separately.

## Diagnostic instrumentation and perturbation

PASS 09 adds six globaltimer reads in the diagnostic dispatcher build and a fixed 1,024-slot record array inside the mapped ring. Slots carry the exact monotonically increasing command ticket and epoch; host snapshot accepts only matching ticket and epoch values with acquire validity. Ring storage remains live until all commands complete and snapshot has copied records. No device allocation or hot-path dynamic allocation is used. Normal production builds omit all these fields and code.

The attribution timestamps are leader-lane observations, not per-CTA body timing. In particular `leader_lane_work` is CTA0's own assigned work, while `work_tail_and_grid_barrier` includes later CTA completion and the production barrier. The record is validly published after the trailing barrier, but the sample set does not timestamp that final barrier separately.

`sync_probe` times equal-count loops of `__syncthreads()` and cooperative `grid.sync()` in isolated kernels for 1, 2, and 4 CTAs. It estimates primitive synchronization cost only, not dispatcher command latency. Results are copied and synchronized outside the timed device interval. Timer resolution limits interpretation.

## Statistics and limitations

Host latency/admission samples report n, median, mean, min, max, population standard deviation and p95 (sample count at least 20). Throughput has one observation per repetition and is reported with the same distribution except p95 is suppressed below 20 samples. Epoch activation and drain are single observations per run and are not stable distribution estimates. Device stage statistics include warmup and measured command records, up to the 1,024-record retention capacity; the per-record ticket/epoch is retained. A full ring intentionally keeps the newest records, and reports the retained count. No records were dropped in checked-in runs.

Polling counters are aggregate runtime counters delta-sampled after warmup; they report host poll iterations and requested/observed sleep totals. They are not a per-command H3 timestamp. Host-observed sleep can exceed requested sleep due to scheduler granularity. Command publication-to-device observation and H3-to-H4 cannot be directly timed with the current clock/API boundaries.

JSON files contain machine environment and configuration, host metrics, polling summaries, device-stage summaries and per-ticket records. PASS08 comparison is descriptive: different harness/build revisions can introduce residual methodology variation. Instrumented execution is not production performance.
