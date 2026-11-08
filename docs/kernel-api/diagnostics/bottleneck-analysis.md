# PASS 09 bottleneck analysis

## Direct observations

All values below are Release measurements on an NVIDIA GeForce RTX 3070 (sm_86), one host process, with five independent repetitions of 30 measured commands after five warmups. The full paired records are in `results/*-off.json` and `*-on.json`; instrumented data is diagnostic only.

| Case | Diagnostic off median host completion | Off throughput median | Poll observations | Enabled vs off completion / throughput |
|---|---:|---:|---|---:|
| Minimal n=1, depth 1, 1 CTA | 102.577 us | 10,000/s | 1.02 polls and 101.3 us observed sleep per command | +0.03% / ~0% |
| Minimal n=1, depth 8, 1 CTA | 103.468 us | 71,899/s | 0.14 polls and 13.8 us sleep per command | -0.08% / +0.18% |
| Arithmetic n=4096, depth 8, 1 CTA | 104.631 us | 33,491/s | 0.29 polls and 28.7 us sleep per command | -0.04% / -0.55% |
| Memory n=1,048,576, depth 8, 1 CTA | 17,590 us | 231/s | 43.3 polls and 4,318 us sleep per command | -1.62% / +0.22% |
| Eight buffers n=4096, depth 64, 4 CTAs | 211.812 us | 71,006/s | 0.17 polls and 16.8 us sleep per command | +47.4% / -19.8% |

Enabled-vs-off deltas are instrumented build execution overhead, not expected production changes. The eight-buffer queued case shows material instrumentation overhead; tiny, arithmetic, and memory cases are near the run-to-run changes in this paired sample. Perturbation is workload-dependent. Tiny cases show host completion clustered around the 50 us requested sleep plus scheduling delay when single outstanding; bounded batches amortize polling. The large memory case's host wait spends substantial wall time in repeated polling/sleep while GPU work also takes milliseconds; without valid host/GPU clock correlation this does not decompose device work versus observation delay.

The tiny depth-1 resident completion median (102.6 us, PASS08 uninstrumented 102.6 us) is much higher than ordinary (PASS08 5.15 us). Its resident throughput is about 10k/s versus ordinary 191k/s. At depth 8, PASS08 ordinary minimal throughput is about 448k/s versus resident 70.8k/s. Resident admission remains faster: this pass sees roughly 0.16–0.24 us median on resident submissions; PASS08 ordinary admission was roughly 1.3–1.5 us. This does not compensate for completion and polling costs in confirmed throughput.

CTA-count sensitivity at tiny depth 8 showed median throughput of 71,899/s (1 CTA), 64,667/s (2 CTAs), and 71,987/s (4 CTAs); host completion medians remained about 103–104 us. These five-run samples do not show a reliable CTA trend.

The existing adaptive host wait policy is a stronger intervention: at tiny depth 1 it measured 7.783 us median completion and 127,850/s, versus fixed wait at 102.577 us and 10,000/s. Adaptive wait performed 57.3 polls/command and observed 0.71 us sleep/command. At depth 8 adaptive achieved 86,666/s versus fixed 71,899/s, but run-to-run variability was substantial (adaptive completion SD 25.55 us; throughput SD 14,801/s). Spinning more aggressively can increase host CPU use; CPU consumption and contention were not measured. This policy comparison supports polling cadence as a high-confidence latency bottleneck for single-outstanding tiny work, but does not prove it is universally best.

## Device-local stage sample

With instrumentation enabled, representative medians were: minimal n=1 total 6.144 us; arithmetic n=4096 total 21.504 us; memory n=1,048,576 total 4.293 ms; multi8 n=4096 total 10.240 us (CTA0 lane work 5.120 us). The apparent dispatch and completion components commonly land at 1.024–2.048 us. Because globaltimer reads quantize at 1.024 us here and instrumentation slows the eight-buffer queued case by about 47%, these are diagnostic observations with coarse resolution, not production timings.

The host poll counters support a high-confidence observation that completion polling/sleep materially contributes to tiny single-command host-observed latency. They do not prove it dominates device-side service time. Publication-to-device observation is unresolved because host/device timestamps are not correlated. No separate per-command device acknowledgement exists.

## Synchronization probe

The isolated equal-count probe ran 1,000 CTA-local or cooperative grid barriers, 20 repetitions, 128 threads per CTA. Median CTA `__syncthreads()` elapsed 18.432 us (18.432 ns/barrier) for CTA counts 1, 2, and 4. Median cooperative `grid.sync()` elapsed 686.080 us at 1 CTA, 687.104 us at 2, and 695.296 us at 4 (about 686–695 ns/barrier). The primitive-only ratio is about 37–38x. These numbers are quantized and do not measure a whole resident command; they do establish that required cooperative grid synchronization can be much more expensive than a CTA barrier. The dispatcher path contains three grid-wide synchronization points per command (selection/broadcast, work completion, trailing phase separation); the no-command loop also synchronizes.

Independent kernel bodies themselves need no inter-CTA cooperation under their contract. SumFloat's collective path requires partial publication and a grid synchronization before reduction. The common dispatcher barriers remain architectural behavior; this experiment does not justify removing or bypassing them.

## Assessment and next step

Highest-confidence bottleneck: fixed host completion observation for tiny single-outstanding work, with high confidence in its effect on host-observed latency: fixed sleep produces about 101.3 us observed sleep/command and ~103 us median completion, while the current adaptive wait policy measures ~7.8 us completion in the same case. A second credible contributor is the production cooperative barrier sequence; primitive probe cost is roughly 0.62 us each at the present timer resolution. No claim is made that either alone explains the full ordinary/resident gap. For large memory work, the measured host-side wait loop also burns several milliseconds in sleep/polling per command, while attribution between execution and observation remains open.

A future, narrowly scoped experiment should evaluate whether the existing adaptive policy should be preferred for tiny single-outstanding workloads, while measuring CPU consumption, contention, throughput stability, and larger bodies. Preserve system-scope acquire/release, stream ordering, timeout/recovery fencing, and resource retirement. Validate with fixed/adaptive tiny depth-1 and depth-8, sustained stress and recovery; reject if correctness changes or throughput/latency regresses beyond run-to-run variation. Any production change requires a separate pass. Common grid barrier restructuring is a lower-confidence follow-up until per-command observation and barrier timing are better resolved.
