# Kernel API PASS 10 results

## Revision and scope

- Starting revision: `975c8dc6d49d38138c93169e587a69dd3f95f351` (`main`, equal to `origin/main`).
- Scope: source-grounded lifecycle/state-chain reconstruction, predictor feasibility, synchronization boundary review and experiment design.
- Production runtime, dispatcher, public API, command ABI and defaults were not changed.
- The pre-existing worktree deletions in `docs/mapping/` and `docs/testing/` were preserved and excluded from the commit.

## Completed work

The detailed package is [PASS 10 state-chain and prediction design](pass10-state-chain-and-prediction.md). It records:

1. Host submission and device ticket state transitions, ownership and ordering primitives.
2. EBU-compatible invariants and proof obligations for admission, publication, execution, completion, retirement, reuse and epoch recovery.
3. Signal availability/cost/leakage analysis and saturating-counter, timing-estimator and state-conditioned predictor candidates.
4. Early/late prediction, cold-start, fallback, timeout, fairness, CPU contention and timing-feedback semantics.
5. Separate host-observation and device-synchronization analysis, including every current dispatcher barrier.
6. A four-arm experiment plan: fixed, adaptive, predictive and prediction-disabled control.
7. Prototype decision and a narrow PASS 11 recommendation.

## Findings

- Host `SubmissionState::Executing` does not establish device start. The resident command's authority is its epoch-qualified monotonic ticket and the device `completed` watermark.
- The host may change a resident command to `Completed` and release its buffer pins only after an acquire observation shows `completed >= ticket`. A prediction, elapsed time, stream query or observed dispatcher phase does not substitute for that proof.
- The device leader's system-scope release store to `completed` follows the whole-grid work barrier. Host acquire observation pairs with that publication. Drain additionally requires confirmed dispatcher exit, successful stream synchronization, settled ticket equality and an empty host queue before mapped ring release.
- Strongest future predictor candidate is the bounded saturating counter. It is simpler and more robust than an estimator under censored polling latency, and less sparse/complex than a state-conditioned table. This is a hypothesis to measure, not an established performance win.
- Current selection/broadcast, empty-decision acknowledgement, work-completion, trailing phase, startup and exit barriers remain mandatory under the shared dispatcher protocol. SumFloat's partial-reduction barrier is separately mandatory for its collective algorithm. Independent body scope does not remove dispatcher-level barriers.
- No prototype, tests or new measurements were performed. Existing PASS 09 values are historical RTX 3070/harness-specific evidence only. A benchmark-only prototype currently lacks a passive public observation API; `status()` invokes the authoritative observe-and-retire path, so a proper private seam is a prerequisite.

## Qualification and limitations

This was documentation-only. `git diff --check` was used on the new package; no source code changed, so no test suite or Compute Sanitizer run was performed. No PASS 10 performance measurements were made. PASS 09 established fixed-wait tiny depth-1 median near 102.6 us and adaptive near 7.8 us with about 57 polls per command in its specific configuration; host CPU utilization was not measured. PASS 09 device timer quantization, diagnostic perturbation, and lack of host/device clock correlation remain limitations.

## Next pass

PASS 11 should add only a private host observation-policy seam with unchanged fixed/adaptive defaults and one authoritative completion/retirement path, then compare a deterministic bounded two-bit predictor in the opt-in benchmark. Add forced early/late and cold-start tests, multi-ticket/ring/epoch qualification, timeout/drain/recovery retention and CPU contention before considering any production policy change. Do not alter dispatcher barriers or command ABI.
