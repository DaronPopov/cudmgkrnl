# MAPPER PASS 10 results

**Status: QUALIFIED**, with the performance scope limited to host-observed API latency. No reduction arithmetic or dispatcher production algorithm was changed in this pass; the added GPU hooks and probes are compiled only into the testing library.

## Revision and environment

- Starting revision: `a18dd12da03b5eb8f5a5408ee4b206c3908e734b`.
- Tested branch: `main`.
- Qualification GPU: NVIDIA GeForce RTX 3070, SM 8.6, 46 SMs, 8 GiB.
- CUDA Toolkit: 13.4.92; driver: 615.71.09; Compute Sanitizer: 2026.3.0.0.
- Fresh Debug and Release test build trees; separate fresh Release production-only tree.
- No test-harness or hardware-originated CUDA fault is claimed. Fault cases inject the existing Runtime control-flow errors while real cooperative work is held pending.

## Correctness and lifecycle

`pass10-reduction-lifecycle.md` maps all ten lifecycle invariants to their owner, mechanism, and test. `pass10-fault-recovery.md` records the detailed fault sequence and observed states.

- Ordinary and resident SumFloat baseline: 33 input sizes, up to 1,048,576 elements; resident CTA candidates 1/2/4/8/16/32/46/64 validated by Runtime occupancy admission. All candidates were accepted on this GPU. Numerical output and completion/drain assertions passed.
- Large-to-small scratch reuse: `1,048,576, 1, 257, 65,536, 7, 4,097` elements at 2/4/8 CTAs. Every output and completion count matched exactly.
- Fault paths: wait timeout, drain timeout, query failure, and recovery synchronization failure all preserved unresolved status and the live ring; input/output release remained rejected. Retry after releasing the real CTA hold confirmed completion, output, and collective retirement. A pending-reduction shutdown test confirmed the accepted submission and epoch were completed/retired by shutdown.
- Collective hold: two- and four-CTA runs paused a worker after publishing its partial but before the cooperative grid rendezvous. Finalization and completion stayed behind the hold and advanced after release.
- Mixed sequences checked ordinary AddFloat→SumFloat and resident AddFloat→SumFloat→ClampedAffine, SAXPY→SumFloat→SAXPY, ClampedAffine→SumFloat, SumFloat→SumFloat, and SumFloat→AddFloat against independent host state, including vector outputs.
- Numerical data at 65,537 elements: zeros, ones, negative ones, binary fractions, near-zero cancellation of large terms, small magnitudes, large finite magnitudes, and deterministic alternating random values. The long-double reference was rounded once to float32. Bound was `2e-7*abs(reference) + 4e-16*sum(abs(input)) + 1e-38`. All ordinary and resident outputs matched the rounded reference exactly in this data set at 2 and 8 CTAs. The nonzero sum of absolute inputs keeps cancellation error bounded without using the large absolute input sum as the main tolerance.
- Fault/recovery repetition: 20/20. Mixed-operation repetition: 20/20. Collective hold phase: 10/10. Ten-epoch reduction stress repetition: 10/10. PASS 07 focused two-CTA Racecheck: 10/10.
- PASS 07 focused reproducer remained intact and passed with its numerical, exactly-once, command identity, and retirement assertions.

## E2E stress and soak

All runs used seed `1010`; zero application mismatches and zero process timeouts were observed. The CSV records the reduction stress runs.

| Run | Commands | SumFloat | Epochs (empty/populated) | Result |
|---|---:|---:|---:|---|
| Reduction stress | 100 | 51 | 1 (0/1) | 100/100 complete |
| Reduction stress | 1,000 | 514 | 10 (0/10) | 1,000/1,000 complete |
| Reduction stress | 2,000 | 1,023 | 20 (0/20) | 2,000/2,000 complete |
| Reduction stress | 10,000 | 5,031 | 100 (0/100) | 10,000/10,000 complete |
| Reduction soak | 10,000 | 5,031 | 200 (100/100) | 10,000/10,000 complete |

Additionally, final Release E2E correctness passed 5/5, integration passed 10/10, the stress suite passed 2/2 (including seeded 2,000-operation stress and reduction stress), and soak passed 2/2 (including the existing 10,000-operation soak and reduction soak).

## Sanitizers and builds

- Full Debug CTest: 9/9 passed.
- Full Release CTest: 9/9 passed.
- Compute Sanitizer Racecheck: full reduction test executable passed, 0 hazards; focused PASS 07 reproducer passed 10/10.
- Compute Sanitizer Memcheck: full reduction test executable passed, 0 errors.
- Compute Sanitizer Synccheck: full reduction test executable passed, 0 errors.
- Fresh production-only Release configure/build passed. A public consumer compiled, linked, and ran the ordinary SumFloat API against the production archive. `nm -C` found no test-hook/probe symbols in that archive.
- Benchmark target rebuilt and a parameter override smoke run passed; CSV contained two resident samples and left device timing empty.

## Performance baseline

`pass10-performance.md` documents sample boundaries, environmental conditions, and limitations. The full Release run collected 900 raw rows for ordinary and resident modes, four representative sizes, and all eight candidate resident CTA counts, with 5 warm-ups and 25 measured samples per case. Runtime occupancy admitted all candidates. Reported measurements are submit admission and public host-observed completion; device-only elapsed time is unavailable and remains blank. Utilization varied and desktop GPU processes were present, with long-tail outliers. The data is a local host-latency baseline and supports no kernel-only speedup claim.

## Scope and remaining risks

The PASS 07 empty-decision acknowledgement and existing work, completion-publication, and retirement barriers are unchanged. No new execution workload, scheduler, allocator, polling default, or dispatcher optimization was introduced. Runtime-injected failures do not model GPU reset, process crash, or driver-level fault behavior. Numerical qualification covers documented finite input data; the Runtime does not scan whole input buffers to reject NaN or infinity. Performance measurement lacks a valid device-only timer on the Runtime-owned stream.

## Reproduction

From the repository root, build `build/pass10-debug` and `build/pass10-release`, then run:

```sh
ctest --test-dir build/pass10-debug --output-on-failure
ctest --test-dir build/pass10-release --output-on-failure
build/pass10-release/cudmgkrnl_e2e --suite stress --seed 1010
build/pass10-release/cudmgkrnl_e2e --suite soak --seed 1010
build/pass10-release/cudmgkrnl_e2e --scenario reduction-stress --seed 1010 --iterations 10000
build/pass10-release/cudmgkrnl_e2e --scenario reduction-soak --seed 1010
compute-sanitizer --tool racecheck --error-exitcode 1 build/pass10-debug/cudmgkrnl_reduction_gpu_tests
compute-sanitizer --tool memcheck --error-exitcode 1 build/pass10-debug/cudmgkrnl_reduction_gpu_tests
compute-sanitizer --tool synccheck --error-exitcode 1 build/pass10-debug/cudmgkrnl_reduction_gpu_tests
```

For sanitizer runs, apply an external process deadline as in the qualification campaign.
