# PASS 09 results

Status: **PARTIALLY QUALIFIED**. The SumFloat implementation and targeted physical correctness checks pass, but the full requested regression, fault, and sanitizer campaign has not yet been completed.

## Environment and evidence

- Starting revision: `89ebb58452aca97cfb481663531f5a0b92c6f37a`.
- GPU: NVIDIA GeForce RTX 3070, SM 8.6, 46 SMs; CUDA 13.4.92.
- Debug configure/build: passed with `/usr/bin/cmake`, CUDA 13.4.92.
- Physical `cudmgkrnl_reduction_gpu_tests`: passed.
- Ordinary path: mixed-sign 8-element sum passed CPU comparison.
- Resident path: exact all-ones results passed for sizes 1, 2, 3, 7, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 777, 1023, 1024, 1025, 4095, 4096, 4097, 65535, 65536, 65537, 262144, and 1048576 at requested CTA counts 1, 2, 4, 8, 16, 32, 46, and 64. All configurations were accepted by cooperative startup in this run.
- Resident mixed-sign 65,537-element input passed a long-double CPU comparison at each of those CTA counts.
- Ordered resident AddFloat→SumFloat returned the expected 72.
- A test-only hold before one CTA's partial publication kept the submission in Executing state and kept both input and output buffers pinned; after release, the command completed and returned 257.
- Twenty consecutive executions of the targeted reduction GPU test passed.
- Full Debug CTest passed: 9/9 registered tests.
- Full Release CTest passed: 9/9 registered tests.
- Release E2E correctness passed 5/5; integration passed 10/10; seeded stress passed 2,000 operations; seeded soak passed 10,000 operations. These existing E2E suites do not include SumFloat.
- Fresh Release production-only build passed; the production archive contained no test-hook symbols. A separately compiled public-header consumer linked and ran an ordinary SumFloat (1+2+3=6) successfully.
- The original PASS 07 two-CTA Racecheck reproducer passed 10/10 runs with zero reported hazards.
- SumFloat Compute Sanitizer Racecheck passed 10/10 full targeted-executable runs with zero hazards. Memcheck reported 0 errors and Synccheck reported 0 errors, each with an external 180-second deadline.
- Alias and zero-count rejection passed in the ordinary path.

## Not yet measured

Other fault-injection modes (wait/drain timeout, query failure, recovery synchronization failure, and shutdown with pending work), broader mixed-command interactions, and performance baselines remain unrun. The current integration test covers AddFloat→SumFloat only. No qualification claim is made for those items.

Reproduce the targeted check with:

```sh
timeout 180s build/pass09-debug/cudmgkrnl_reduction_gpu_tests
```
