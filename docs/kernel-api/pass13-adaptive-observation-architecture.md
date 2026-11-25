# PASS 13 — Adaptive Observation Architecture

## Contract and boundaries

Resident host completion has three separate responsibilities:

1. **Scheduling** chooses when `Runtime::wait()` attempts another observation.
2. **Verification** remains in `Runtime::Impl::observe_persistent()`: it acquire-loads the system-scope `completed` watermark and qualifies ticket, epoch, and submission-record generation.
3. **Retirement** remains in that same verified path: it marks records complete and releases retained resources only after the completion evidence is qualified.

`SchedulingDecision != CompletionEvidence`. Fixed and adaptive scheduling both enter the same observation path; neither can complete a record, release a pin, or transfer ownership. Stream-query failures and the existing 30-second timeout retain their current error and recovery behavior. CUDA dispatcher barriers, device publication, command ABI, epoch ownership and public command semantics are unchanged.

## Production policy roles

Adaptive is the recommended low-latency policy for resident command waits. It performs 64 immediate re-observation opportunities, then sleeps for 1, 2, 4, 8, 16, 32, and at most 50 microseconds between normal verified observations. Its per-wait cadence state is private, constant-size, and allocation-free in [`adaptive_schedule.hpp`](../../src/runtime/adaptive_schedule.hpp). The fixed 50 microsecond policy remains available for callers prioritizing lower host CPU activity and as the compatibility default.

PASS 09 measured minimal depth-1 median completion at 7.783 microseconds adaptive versus 102.577 microseconds fixed, with 57.3 polls per command; PASS 12 reproduced 7.81 versus 104.46 microseconds and about 7.43 versus 3.06 microseconds thread CPU per command. Adaptive improves small-work host-observed latency at the cost of more polling and CPU. The evidence does not establish that adaptive is universally preferable: depth-8 and larger workloads show wider tails and often little policy separation, and sustained process CPU utilization, multiple waiters, and concurrent submission latency were not fully qualified. Therefore the production default remains fixed pending that evidence; adaptive is explicitly the recommended opt-in when low latency matters more than CPU use.

The default decision is intentionally a configuration choice only; `RuntimeConfig::WaitPolicy` and the public selection API remain unchanged.

## Cadence implementation

[`AdaptiveSchedule`](../../src/runtime/adaptive_schedule.hpp) owns only the per-call cadence counters. Its transition is deterministic: 64 calls return zero delay; subsequent calls return the current backoff and double the next backoff, capped at 50 microseconds. A zero delay simply returns control to the existing loop, which performs the same acquire-verified observation and stream-query/deadline checks. Fixed scheduling still requests 50 microseconds. Diagnostic builds map fixed/adaptive to the same cadence helper; predictive and 10 microsecond disabled controls stay within the diagnostic controller and are not selectable from production `RuntimeConfig`.

The waiter continues to hold the runtime mutex across the wait loop and sleeps. This pass does not change mutex scope. Adaptive therefore reduces sleep-induced lock occupancy compared with fixed in short work, but can consume more host CPU and repeatedly contend for the lock. No lock fairness guarantee is added. Releasing the lock would require a separate lifecycle, resource pinning, record-generation, and concurrent retirement proof.

## Why prediction is not advancing

PASS 12 decision traces showed that 99.15% of depth-1 predictor decisions selected its fixed 8 microsecond fallback. A CUDA-free host probe measured about 52 microseconds median wake-up overshoot for requested sleeps across 1–50 microseconds. The predictor's observation-selected history is interval-censored, and elapsed time after entering `wait()` does not encode queue age. It did not outperform the deterministic control in a repeatable way. The predictor remains useful only in diagnostic/test builds as a negative experiment; its table is not present in the ordinary production runtime object and it has no completion or retirement authority.

## CPU and synchronization tradeoffs

Adaptive polling is a host observation strategy. It does not replace `__syncthreads`, cooperative grid barriers, release publication, acquire completion observation, or stream error checks. Device synchronization provides ordering and coordination obligations that host timing cannot supply. No CUDA synchronization is changed by the wait cadence.

The expected tradeoff is lower host-observed latency for short resident work and higher host CPU use due to repeated acquire observations. For larger commands, fixed sleeps may save CPU while adding little meaningful relative latency. Host thread CPU time, process CPU utilization, completion latency, throughput, lock hold, and contender latency must be read together; a faster host return is not a device execution speedup.

## Revisit criteria

Revisit this architecture only if controlled same-build measurements establish a concrete unmet latency/CPU requirement, or if new evidence demonstrates that sustained CPU utilization or lock fairness is unacceptable. Such work must first qualify concurrent waiters, status calls, submissions, buffer operations, timeout/drain interactions, and recovery while preserving the single acquire-verified retirement path. New predictors or device synchronization changes are outside this architecture pass.

## Reverified policy selection

The [2026-11-11 verification](polling-verification-20261111.md) confirms adaptive as the preferred option for latency-sensitive short resident commands when host CPU is available. It retains fixed as the general default and records the measured arithmetic/memory limits.
