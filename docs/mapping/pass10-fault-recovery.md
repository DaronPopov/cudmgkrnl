# PASS 10 SumFloat fault and recovery evidence

Tests reuse the existing `Fault::WaitTimeout`, `Fault::DrainTimeout`, `Fault::WaitQuery`, and `Fault::RecoverySync` hooks in `src/testing/runtime_test_hooks.hpp`. Every scenario holds an actual cooperative CTA before partial publication so the failure is deterministic and bounded.

| Path | Injected sequence | Observed state and lifetime evidence | Recovery evidence |
|---|---|---|---|
| Wait timeout | Hold CTA 1; submit; arm `WaitTimeout`; call `wait`. | Exception returned; submission remained `Executing`; epoch remained `Active`; input/output release rejected; ring remained live. | Release CTA, retry `wait`, drain, compare output, and confirm ring retired. |
| Drain timeout | Hold CTA 1; arm `DrainTimeout`; drain. | Exception returned; epoch became `Failed`; submission remained `Executing`; input/output release rejected; ring remained live. New submission and epoch start were rejected. | Inject one `RecoverySync` failure and verify retention; release CTA; retry drain; submission completed, output matched, epoch retired and ring freed. |
| Query failure | Hold CTA 0; arm `WaitQuery`; wait. | Query error propagated; epoch became `Failed`; submission remained `Executing`; new work was rejected. | Inject one `RecoverySync` failure and confirm ring retention; release CTA; retry drain; output and completed status were confirmed. |
| Recovery synchronization failure | Applied after both failed drain and failed query. | The recovery call threw while the existing ring remained live and submission unresolved. No resource release was allowed. | A later non-injected stream synchronization confirmed command completion before ring reclamation. |

The test-only `persistent_ring_live()` probe verifies the actual Runtime ring ownership boundary; pin rejection alone is not treated as proof of scratch lifetime. The full GPU test executable also exercises a hold after partial publication but before `grid.sync()`: the finalized-ticket probe remains zero, submission remains Executing, and epoch completion does not advance until the held CTA is released. CTA counts are 2 and 4 for this phase test.

The injected failures are Runtime control-flow simulations around real pending CUDA work, not hardware-originated CUDA driver faults. Hardware fault/reboot behavior remains outside this test's claim.
