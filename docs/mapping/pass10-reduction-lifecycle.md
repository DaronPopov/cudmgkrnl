# PASS 10 SumFloat lifecycle invariants

This document separates the implementation's ordering guarantees from the tests that observe them. The resident branch keeps the PASS 07 empty-ticket acknowledgement and all existing command completion, publication, and retirement barriers.

| Invariant | Owning component and mechanism | Physical coverage |
|---|---|---|
| A. Input lifetime | Runtime `SubmissionRecord` holds the input `BufferHandle`; `Slot::in_flight` prevents release until completed-ticket acquire observation. | Wait, drain, query, and recovery faults assert input release rejection while a CTA is held. |
| B. Output lifetime | Same submission reference path holds the output until final scalar publication and completion settle. | Delayed worker tests reject output release and verify the final scalar after recovery. |
| C. Scratch lifetime | `PersistentCommandRing::reduction_partials` belongs to the mapped Runtime ring. The ring is freed only after dispatcher state 2 and successful stream synchronization. | Test-only `persistent_ring_live()` remains true on injected recovery-sync failure and false after successful drain. |
| D. Scratch generation integrity | Every CTA release-stores one current-command partial, including zero-work CTAs (which publish zero). The next ticket cannot execute until the current ticket passes the existing work and completion barriers. | Large-to-small sequence 1,048,576 / 1 / 257 / 65,536 / 7 / 4,097 at 2/4/8 CTAs; each output is checked exactly. |
| E. Collective contribution completion | Uniform SumFloat branch; unconditional CTA `__syncthreads`; system-scope partial stores; unconditional cooperative `grid.sync()` before leader reads. | Pre-partial and post-partial CTA holds at 2/4 CTAs assert no finalization or completion occurs early. |
| F. Final-output ordering | Leader writes output after the partial grid rendezvous. Existing work `grid.sync()` follows before leader release-publishes `completed`; the publication grid barrier remains separate. | Test-only finalized-ticket probe, submission status, epoch counters, and final CPU result are checked. |
| G. Safe failed-epoch handling | Timeout/query failure marks the epoch failed or unresolved according to the existing API. Neither implies device exit. | Injected wait/drain/query tests assert Executing status, retained buffers/ring, and rejection of new submissions/epochs as applicable. |
| H. Confirmed recovery | `recover_or_drain_dispatcher()` publishes stop, performs real stream synchronization, observes completed tickets, then frees ring storage. | RecoverySync is injected once; tests verify retention, release the CTA hold, retry, then verify completion and retirement. |
| I. Ordinary/resident consistency | Ordinary kernel uses Runtime stream and submission records; resident path uses the same descriptor and submission lifecycle. Both overwrite one scalar. | Ordinary and resident paths compare against a long-double oracle across the numerical dataset. |
| J. Collective retirement | Stop is observed after accepted tickets drain; all CTAs reach the existing retirement rendezvous; Runtime checks kernel state and synchronizes the stream. | Epoch retirement, ring-live state, and output are checked after hold recovery at 2/4 CTAs. |

Test-only holds and phase probes are compiled only into `cudmgkrnl_runtime_test`. No production synchronization primitive was added for observability.
