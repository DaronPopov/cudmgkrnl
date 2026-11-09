# PASS 10 — Execution State Chains and Predictive Observation

## Scope and evidence

This pass reconstructs the current implementation at `975c8dc6d49d38138c93169e587a69dd3f95f351`. The checkout was on `main`, equal to `origin/main`. The worktree already contained deletions in `docs/mapping/` and `docs/testing/`; this package does not restore or stage them. Source references below describe this revision, not a proposed implementation. The runtime and dispatcher remain unchanged.

Primary sources: `src/runtime/runtime.cpp`, `src/cuda/persistent_dispatcher.cu`, `src/cuda/persistent_dispatcher.hpp`, `src/execution/submission_records.cpp`, `include/cudmgkrnl/runtime.hpp`, `docs/kernel-api/architecture.md`, PASS 08/09 results and diagnostic boundary, bottleneck and timing documents, and `benchmarks/kernel_api/diagnostics/`.

## 1. Execution-state inventory

There are two related but distinct state machines: host submission/ownership state and the device dispatcher's ticket progress. `SubmissionState::Executing` means admitted/launched or published and awaiting settlement; it does not mean the device has acknowledged starting that submission. There is no per-command device-start acknowledgement in the production protocol.

### Host and device transition graph

```text
Host record:
  reusable/old terminal record
    -> Submitted                 acquire_reusable(), generation advances
    -> Admitted                  validation complete, distinct buffers pinned,
                                 record queued under Runtime mutex
    -> Executing                 ordinary launch enqueued OR resident command
                                 payload written and ticket release-published
    -> Completed                 ordinary: stream synchronization; resident:
                                 acquire-observed completed ticket >= record ticket
    -> reusable                  terminal and references_held == false

Exceptional host paths:
  pre-publication setup failure -> Cancelled (rollback acquired references)
  launch/query/synchronization failure -> Failed or epoch Failed; pins retained
  confirmed recovery/stream drain -> settled terminal, references released
  failed/unconfirmed recovery -> unresolved; ring and referenced resources retained

Resident device progress (single ordered ticket stream):
  published ticket n
    -> leader acquire-loads published and selects n
    -> cooperative grid broadcast/selection barrier
    -> all CTAs execute their assigned work (or collective body)
    -> work-completion grid barrier
    -> leader release-stores completed = n
    -> trailing grid barrier separates completion publication from next phase
    -> next dispatcher iteration

Epoch:
  absent/retired -> Starting -> Active -> Draining -> Retired
                       \-> Failed -> confirmed recovery/drain -> Retired
```

The host's `Admitted` and `Executing` transitions and the device's selection/body phases do not have a one-to-one observable handshake. Resident ticket `n` may be published while `completed < n`; that only establishes lack of verified completion at that observation. A ticket at or below an acquire-loaded `completed` value is device-published completion because the leader advances that value only after the work barrier. The monotonic ticket is scoped to the ring's epoch; the host record also carries epoch generation and record generation.

| Boundary | Authority and ordering | Ownership / consequence |
|---|---|---|
| Admission | `submit_*` validates Runtime identity, handle generation/status, bounds, access and alias rules, queue capacity and ticket limits while holding `Impl::mutex`. | No device use before validation. Distinct buffer slots are pinned (`in_flight`) before dispatch; rollback on setup failure releases acquired references. |
| Command preparation/publication | Host writes command into `(ticket-1) % capacity`, associates ticket with record and epoch, then system-scope release-stores `published`. | Runtime alone owns mutable host lifecycle, ring and stream. Release publication orders payload before device acquire-load. |
| Device selection | Dispatcher leader system-scope acquire-loads `published`, chooses ticket/exit and `grid.sync()` broadcasts the decision. | All CTAs must see the same command/exit decision before accessing command data or reusing shared dispatch fields. |
| Body and collective work | Every CTA executes its strided assignment. `SumFloat` CTA leaders release-store partials, then a grid barrier; leader acquire-loads all partials and writes output. | Bound buffers remain pinned. Independent body means no body-required cross-CTA cooperation; dispatcher still has collective barriers. |
| Device completion publication | Work barrier completes all CTAs; leader system-scope release-stores `completed=ticket`, then all CTAs pass trailing grid barrier. | Release store is authoritative resident completion evidence; ticket order also confirms all earlier tickets. |
| Host observation | `observe_persistent()` system-scope acquire-loads `completed`; records whose same-epoch ticket is covered become `Completed`. `wait()` also queries stream, checks deadline and sleeps according to configured policy. | Only verified value changes completion state and releases pins. Host polls and device phases are distinct observation domains. |
| Ordinary completion | Ordinary CUDA kernels enqueue on Runtime-owned stream; `wait()` uses `cudaStreamSynchronize`. `synchronize()` likewise confirms stream completion before settling records. | A successful enqueue is not completion. Failed synchronization marks failure and does not prove device use has ended. |
| Retirement/reuse | Completed persistent records leave queue; `SubmissionRecords::acquire_reusable()` only reuses terminal records without held refs. Ring slot wrap is safe only because monotonic ticket/backpressure and buffer ownership prevent overwrite/use-before-completion. | Buffer `release()` rejects `in_flight != 0`; allocation retirement is stream ordered. Generation checks prevent stale record/handle reuse. |
| Epoch drain/recovery | Release-store stop; dispatcher drains all prior publications; host checks kernel state, queries and synchronizes stream, observes completions, requires `published == completed` and empty queue, then frees mapped ring. | Timeout/query/sync failure retains ring and unresolved pins. Recovery failure is not permission to discard work. Only confirmed exit permits ring release/new epoch. |

`wait()` is serialized under the Runtime mutex in this revision. Its initial observation can retire already-completed records. For a pending resident record it repeatedly observes `completed`, queries the stream, enforces a 30 s deadline, counts polls and either fixed-sleeps 50 us or follows the opt-in adaptive policy (64 immediate polls, then 1,2,4,...,50 us sleeps). Query errors fail the epoch and leave completion unconfirmed. Poll scheduling may change when the host checks, but does not alter this state machine.

Cancellation is not device preemption: `Cancelled` is used for host-side rollback and shutdown settlement paths, not evidence that executing GPU work stopped. Shutdown/drain must first prove stream/dispatcher retirement before resource release.

## 2. EBU-compatible invariant model

EBU is used here as a conceptual ownership discipline, not as a repository dependency. The current single `Runtime::Impl` mutex is the authority for mutable host records, slots, queue and epoch state. Device-visible publication/completion fields use explicit system-scope CUDA atomics; host locks alone do not establish host/device visibility.

For command `c`, ticket `t`, epoch `e`, and its distinct resource set `R(c)`:

```text
Admitted(c) => Validated(c) && OwnerRuntime(c) && PinsHeld(R(c))
Published(c) => Admitted(c) && PayloadInitialized(c) && ReleasePublished(t,e)
DeviceMayUse(c) => Published(c) && DeviceAcquireObserved(t,e)
CompletionVerified(c) => AcquireObserved(completed[e] >= t)
Retirable(c) => CompletionVerified(c) && OrderingValid(c,e,t) && ResourcesSafe(R(c))
ResourcesSafe(R(c)) => no device access can remain && each pin released exactly once
RingFree(e) => DispatcherExitVerified(e) && StreamRetired(e) && QueueEmpty(e)
```

`OrderingValid` includes the fact that tickets are monotonically assigned and executed by this one dispatcher in order, with the work barrier before the release publication. It also includes record and epoch identity matching; a numerically large ticket from another epoch or reused record generation is not evidence for `c`.

### Transition proof obligations

1. **Admission:** validate all inputs and policy; validate each unique resource; check all capacities/counters before pinning. Acquire pins transactionally. If record/queue setup throws, rollback the acquired prefix and make no device-visible publication.
2. **Publication:** reserve a ticket that cannot wrap; select a ring slot that cannot still be consumed by a prior generation; fully write payload and record association; release-store `published`. Do not let a predicted dispatch or host elapsed time stand in for the release/acquire edge.
3. **Device selection:** leader acquire-load sees a publication; collective broadcast makes ticket/exit decision uniform. Each CTA reads only the selected, still-live slot. Empty decision must be collectively acknowledged before leader reuses shared dispatch state (the source includes a dedicated no-ticket barrier for this case).
4. **Execution completion:** every CTA that owns body work reaches the common work barrier; for `SumFloat`, each partial is published before reduction reads it and the output is complete before common completion publication.
5. **Completion:** leader release-stores the consumed ticket only after whole-grid body completion. Host acquire-loads it and associates the evidence with the exact ticket, record generation and epoch. Prediction and stream-query `cudaSuccess` alone do not advance resident command completion: the field value is the per-command protocol authority.
6. **Retirement:** update record terminal state and release each pin exactly once under the host authority; remove from queue only after verified completion. A later ticket can imply an earlier ticket only because the current protocol is ordered and tickets are monotonic within the epoch.
7. **Ring reuse:** do not overwrite a command payload while any CTA can still read that slot. Capacity/backpressure and completion progression must be proven against wrap, not inferred from queue length alone.
8. **Epoch transition:** no new epoch while prior ring is live, failed or unresolved. Stop publication must drain earlier commands. Free mapped memory only after kernel-exit state and stream synchronization succeed and all published commands settle.
9. **Failure:** timeout, cancellation request, query error or failed synchronization leaves uncertain work unresolved and resources owned/retained. Recovery can release them only after a positive synchronization/termination proof; another recovery failure preserves the unresolved state.

Multiple outstanding submissions share an ordered completion watermark. Completion of ticket `t` means all tickets `<= t` have passed the body's whole-grid completion point. Submission record reuse is independently guarded by record generation and no-held-reference checks. At epoch boundaries, a ticket watermark is not carried as authority to a successor ring. Epoch history retention/eviction must not permit a stale handle to validate against a recycled generation.

## 3. Presumption-vector predictor

The safe target is *when to perform the next existing host observation*. The predictor returns a delay or immediate-poll recommendation; it cannot set `Completed`, release pins, infer dispatcher exit, free a ring, or amend an epoch. Every scheduled observation still executes the existing authoritative `completed` acquire load and the current stream/error/timeout handling.

### Signal inventory

| Signal | Exists now / protocol-neutral observability | Cost and leakage/utility concerns |
|---|---|---|
| Workload class and geometry | Operation, element count and logical geometry are present in submission metadata/command; registered entries have operation/class and count. | Near-zero host cost to bucket at admission, but command completion tail depends on code, data, clocks and contention. Geometry alone is a weak proxy; pointers/content must not be sampled. |
| Queue depth | Host `queue` and outstanding count exist under `Impl::mutex`; ring published/completed are observable. | Cheap under current lock, but lock-held predictor reads add work and depth is correlated with batch timing. Snapshot must be internally consistent. |
| Resident CTA count | `RuntimeConfig::persistent_worker_ctas` fixed per epoch. | Already known; may affect service time but not dynamic resident occupancy. It does not reveal current progress. |
| Epoch state | Host-owned epoch states exist. | Cheap and useful as an eligibility/fallback guard, not a completion estimate. Starting/Draining/Failed must bypass prediction for lifecycle semantics. |
| Time since publication | Host steady clock can be captured at/after `submit` return; exact H2 publication timestamp is internal and not exposed. | Clock read is low cost, but timestamp at return includes admission overhead and cannot be directly aligned to device time. It is elapsed time, not proof or future leakage. |
| Recent latency history | Host can sample submit-to-verified-wait-return; exact H3 vs H4 is fused today. | Low-cost bounded online stats; samples are censored by polling cadence, host scheduling and ordered batched waits. Must not learn from timeouts as completed latency. |
| Previous poll success/failure | Poll loop knows acquire-watermark and requested ticket. | Very cheap but observations are policy-selected: outcomes are biased by past delays. Record whether a poll was scheduled at predictor threshold; avoid treating clustered repeated polls as independent. |
| Variance/confidence | Derivable from fixed-size count/mean/variance of verified completion latencies, grouped conservatively. | Bounded arithmetic cost; cold/low-count/high-variance groups must fall back. Tail changes and clocks make stale history dangerous. |
| Device state transition history | Production protocol exposes only published/completed and epoch startup/exit; detailed CTA phases are test/diagnostic instrumentation, not production. | Polling the same watermark is protocol-neutral. Adding acknowledgements/phase fields changes ABI/protocol and device traffic; excluded from this pass. Diagnostic phases perturb execution and cannot train production policy. |
| GPU clock/utilization or CTA occupancy | Not sampled by this runtime. | External telemetry can be stale, costly, device-global and perturbing; no per-command ownership relation. Exclude initial predictor. |

No host-observable signal reveals future device completion. Work class and previous latencies are prior information only. Adaptation to time-varying load is possible but can lag. Poll outcome labels (found / not found) are produced by verified observations and can train a scheduling heuristic, while only the acquire-loaded watermark authorizes state transitions.

### Candidate families

**A — saturating counter (recommended first prototype).** Use a small counter per bounded workload bucket and coarse elapsed-time stage. At a scheduled observation, increment toward “likely ready” if the acquire watermark covers the ticket; otherwise decrement. A two-bit counter is deterministic and compact. Stage boundaries should be logarithmic or a handful of fixed buckets; no unbounded exact-latency map. Strength: tiny state/update cost and robust to outliers. Limitation: learns the sampled polling policy, reacts slowly to changed load, and stage/class sparsity needs conservative cold-start. Estimated overhead: a few integer operations plus lookup under the existing lock; measure rather than assume.

**B — timing estimator.** Maintain bounded online mean/variance or a conservative quantile proxy of verified submission-to-observation-return latency; schedule an observation near a conservative lower quantile minus uncertainty margin. Strength: directly optimizes when a useful check might occur and can track a latency scale. Limitation: label is poll- and scheduler-censored (actual completion lies between last miss and first hit), and wait-return includes observation delay; high variability can produce oversleep or spin. Storage/update are small, but estimator policy and calibration are more complex. Use completion intervals where possible, not point labels; host/device clocks remain uncorrelated.

**C — state-conditioned predictor.** Combine class/geometry bucket, queue depth, epoch state, CTA count and poll history in a bounded table or small decision rule. Strength: represents known workload and queue effects. Limitation: combinatorial sparsity, unstable high-dimensional buckets, lock/cache footprint and overfitting to harness. Most signals add little beyond policy context; state-conditioned rule is justified only after A/B show repeatable class or depth interactions. Highest overhead and complexity of the three.

Start with A as a benchmark policy, retaining B only as a comparison. C is not justified until the signal ablation demonstrates gain over A. Use fixed arrays (e.g. at most 16 workload buckets x 4 stages) and fixed-width counters; unknown/overflow bucket uses fallback. A predictor must not acquire a second lock, allocate per poll, or add device-visible fields.

## 4. Misprediction, fallback, fairness

* **Early:** scheduled poll observes `completed < ticket`; record a miss, update the bounded heuristic, then schedule another bounded observation. No command state, pins, queue membership or ring ownership change.
* **Late:** watermark already covers ticket; the next scheduled poll observes it and normal completion processing runs. The penalty is extra host-observed latency (and delayed pin release), not a device execution change.
* **Cold, unknown, low confidence, high variance, stalled progress:** use deterministic bounded fallback. A proposed first experiment uses a maximum wait between observations (e.g. no greater than the current 50 us fixed interval) and always preserves the existing 30 s deadline. Reaching fallback does not cancel work or imply failure/completion.
* **Timeout/query failure:** preserve current exception and failed-epoch behavior. The timeout leaves pins held. The predictor cannot extend the deadline, convert query failure into completion, or suppress recovery.
* **Fairness/contention:** `wait()` currently holds the Runtime mutex across polling/sleep. More immediate polls can block submissions, status queries, drains and other waiters and raise CPU use; later polls delay buffer reuse and subsequent host work. The experiment must report lock contention and compare a single waiter with competing submit/status/drain threads. Any later lock-scope change is a separate concurrency pass.
* **Timing feedback:** immediate-poll-heavy schedules create more labels and can appear more “accurate” while consuming CPU; sleeping schedules censor completion time. Compare equal observation budgets or report the full latency/CPU/poll tradeoff, track prediction calibration by scheduled stage, and use a prediction-disabled harness control.
* **Liveness:** with progress in the device and functioning CUDA/host scheduling, the bounded fallback continues observations until authoritative completion or the existing timeout/error path. Predictor accuracy is not a liveness precondition. A permanent device stall remains governed by the timeout and recovery protocol.

## 5. Observation versus device synchronization

Host observation changes sampling cadence only. Device barriers coordinate participating CTAs and establish phase/order guarantees; host prediction cannot replace either a collective rendezvous or release/acquire publication. The dispatcher uses common barriers even for Independent bodies because the dispatcher itself shares command/exit selection and state. SumFloat adds its reduction barrier.

| Current boundary | Source-grounded purpose | Current protocol status | Future restructuring feasibility / evidence needed |
|---|---|---|---|
| Startup `grid.sync()` after leader stores `kernel_state=1` | Every CTA has joined before dispatcher loop; readiness is a grid-wide launch state, not just a leader-local write. | Mandatory for current cooperative startup contract. | Could change only with proof that every CTA's use/exit and host readiness observation remain safe; no evidence in PASS 09. |
| Per-iteration selection/broadcast `grid.sync()` after leader writes `dispatch_ticket`/`dispatch_exit` | Makes the one leader decision visible to all CTAs before their branch/command access; aligns collective path. | Mandatory under shared ring fields and current grid-wide dispatch. | Potential redesign needs different selection distribution or CTA work assignment plus memory-order proof; prediction is irrelevant. |
| Zero-ticket acknowledgement `grid.sync()` | No body work barrier exists on empty path; ensures all CTAs consumed the empty decision before leader reuses `dispatch_ticket`/`dispatch_exit`. | Mandatory for current shared fields on no-command continuation. | Could be removed only if state is double-buffered/per-CTA or independently versioned with formal reuse proof and stress evidence. |
| SumFloat partial reduction `grid.sync()` | All CTA partials are release-published before leader acquire-loads/reduces them. | Mandatory for current collective algorithm. | Independent-only fast path may skip this body-specific barrier by existing branch; a different collective algorithm needs its own proven completion protocol. |
| Common work-completion `grid.sync()` | Prevents leader publishing ticket completion until every CTA has finished its assigned body work; protects output/resource completion semantics. | Mandatory for current ticket completion watermark, both Independent and Collective bodies. | Independent completion could eventually use per-CTA completion aggregation/ordered completion counter, but every CTA's work and memory visibility must be proven before host retirement. Need race/sanitizer, multi-CTA and held-CTA tests. |
| Trailing post-completion `grid.sync()` | Prevents any CTA advancing into next selection/iteration before leader publishes `completed`; separates reuse of dispatcher phase/shared state from prior completion. | Mandatory for current phase protocol. | Could change only with a proof that no CTA can observe/reuse next command state before prior publication and that ticket order remains authoritative. Current probe timing is insufficient. |
| Final exit `grid.sync()` before leader stores `kernel_state=2` | Ensures all CTAs have exited the dispatcher loop before host can treat leader's state as whole-kernel retirement. | Mandatory for mapped ring free and epoch retirement. | Alternative needs an equivalent device-wide exit proof and successful stream retirement. Never predict exit. |
| Host `completed` acquire load; stream query/synchronize | Host-side observation/error detection. The system-scope acquire pairs with device release; stream synchronization confirms kernel retirement in drain. | Acquire and drain synchronization mandatory under current protocol. Poll interval is adjustable; correctness checks are not. | Cadence is feasible to experiment with. A new completion field or per-CTA protocol is an ABI/lifecycle redesign requiring separate proof. |

PASS 09 isolated probe measured cooperative grid barriers materially above CTA-local barriers, but primitive-only costs are not an argument to remove any boundary. For Independent work, body-level inter-CTA synchronization is unnecessary by contract, while current dispatcher barriers remain required by the dispatch protocol. Collective work has both dispatcher and reduction-specific obligations.

## 6. Quantitative experiment plan

### Baseline and controlled arms

Use PASS 08 ordinary/resident comparison only as context; use PASS 09 diagnostic-off resident benchmark and fixed/adaptive controls as the directly relevant baseline. Values are target/harness-specific: fixed tiny resident depth-1 median 102.6 us and 10,000/s; adaptive 7.8 us and 127,850/s with 57.3 polls/command. PASS 09 depth-8 adaptive was variable. These are not universal characteristics. Adaptive's host CPU utilization was not measured.

Run four arms with identical bodies, device configuration, queue depths, input preparation, warmup, iteration count and correctness checks:

1. **Fixed:** existing 50 us observation sleep policy.
2. **Adaptive:** existing 64 immediate polls then exponential 1..50 us sleep policy.
3. **Predictive:** opt-in benchmark-only policy selecting next observation time, always using existing acquire-load/query/timeout and retirement path.
4. **Prediction-disabled control:** same predictor-enabled harness, counters, timestamps and control flow, but ignores prediction and applies the paired baseline policy. This identifies harness/instrumentation cost.

Do not put a predictor in production `Runtime` for this experiment. A benchmark-only driver can schedule observations around existing public `wait()` only if the runtime API permits nonblocking status/observation without changing behavior; currently `status()` itself calls `observe_persistent()` under the same mutex. Therefore the first implementation scope must add a diagnostic-only benchmark seam or use an isolated copy of the existing host loop that shares the authoritative completion function. Do not duplicate completion/retirement logic. If no such seam can be isolated without production changes, defer prototype and specify it as the next experiment prerequisite.

### Workloads and measurements

Matrix: minimal n=1 and arithmetic n=4096 for observation-dominated cases; memory n=1,048,576 to check long work; Multi8/bindings at n=4096; depths 1, 8 and at least one deeper queue within configured capacity; 1 and 4 CTAs; isolated and controlled CPU contention. Repeat paired arms in randomized order across independent runs, with enough samples for p50/p95/p99 (target >=1,000 verified command latencies per primary cell; suppress tail quantiles when sample count/independence is inadequate). Preserve existing ring-wrap (>=1,100 accepted commands) and sustained/recovery coverage for any integrated test seam.

Report per arm and cell:

* host submit-to-verified-completion return latency p50/p95/p99 and full sample count; these include waiting/polling and are not device execution time;
* confirmed completions/second, counting only verified completions;
* polls per command, poll outcomes, requested sleep and observed sleep distributions/sums;
* host process CPU time and sampled CPU utilization, plus mutex contention and competing-operation delay;
* prediction hit rate at scheduled stage, false-early frequency, lateness (time from estimated target to first verified observation, host-clock domain), calibration/confidence by workload/depth, and cold-start behavior;
* predictor state-update/selection CPU time measured independently where possible, plus enabled-vs-disabled control delta;
* queue-depth, geometry/class, CTA-count, sustained-run and post-recovery sensitivity.

An early prediction is a miss at that observation. A late prediction is measured against the predictor's proposed target and next verified host observation; actual device completion timestamp is unavailable. Do not label a host estimate as measured device completion time. PASS 09 device `%globaltimer` is leader-local and coarse (~1.024 us effective resolution), while host time is `steady_clock`; never subtract or correlate them. Diagnostic instrumentation has workload-dependent perturbation (up to +47.4% latency in PASS 09 Multi8 paired case), so production-equivalent policy runs should be diagnostics-off; use separate low-overhead counters or paired controls.

### Environmental controls and gates

Record GPU model, driver/runtime/compiler, clocks/power/temperature/utilization when available, host CPU/scheduler load, build type, policy and seed. Do not lock clocks with privileged controls. Interleave/randomize arms to reduce clock/order bias; use repeated paired runs and report spread. Keep background GPU clients unchanged or establish they are absent before run. Separate harness counters from diagnostic builds. Avoid simultaneous profiler and benchmark runs.

Accept a predictive policy for another design pass only if it beats the matched baseline on predeclared host latency/throughput objective in the targeted workload class, with confidence intervals excluding run-to-run noise, while not increasing CPU cost/contending operations beyond an explicitly accepted bound. It must preserve timeout/recovery/resource lifetime tests and have no correctness differences. A win in p50 with a p95/p99 or CPU regression is not an unconditional win. No result can be described as device execution speedup without a valid device execution measurement.

## 7. Prototype decision and next pass

No prototype was added. Current `wait()` both performs observation and retirement under one mutex, while public `status()` also triggers observation; there is no independent non-retiring observation API. A standalone predictor around public calls would therefore either mismeasure poll outcomes or duplicate/alter authoritative completion handling. The safe narrow path is to first refactor an internal, unchanged-authority observation seam with a benchmark-only policy adapter, then run policies in an opt-in benchmark target. That seam itself is correctness-sensitive and should be a separately reviewed implementation step with no default/API/ABI change.

Recommended PASS 11 scope: introduce a private host-side `ObservationPolicy` seam behind the existing `wait()` loop (fixed/adaptive behavior byte-for-byte equivalent by default), and a benchmark-only deterministic two-bit saturating-counter policy with a fixed small bucket/stage table, bounded max interval and unknown/cold fallback. It may choose only the next delay; the existing acquire-load, query/error, deadline, retirement and pin-release path stays singular. Add tests for cold start, forced early/late schedules, disabled control, multiple outstanding tickets, ticket/ring wrap, epoch qualification, timeout, drain, failed recovery retention and CPU contention. First establish a benchmark mechanism that records outcomes without public API/command ABI changes; if the seam cannot remain isolated, do not prototype.

## PASS 10 disposition

The architecture hypothesis is feasible only as host observation scheduling. Strongest candidate is A, the saturating-counter policy: its storage and updates are bounded and it can learn a few coarse “poll likely useful” stages without introducing a timing model or another lifecycle authority. It still needs to demonstrate improvement over existing adaptive waiting and account for its policy-induced labels. State-conditioned C is premature. All current dispatcher barriers and system-scope release/acquire edges remain mandatory under the present protocol. This pass changed documentation only; no tests or measurements were run because no code changed. PASS 09 measurements are prior evidence and are not new PASS 10 results.
