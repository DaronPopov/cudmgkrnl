# MAPPER PASS 07 root cause

## Classification

**CONFIRMED PRODUCTION DEFECT: dispatch-decision reuse on the empty path lacked a reader
acknowledgment.** No test-oracle defect or Compute Sanitizer limitation was established.

## Mechanism

The leader wrote shared `dispatch_ticket` and `dispatch_exit`, then all threads rendezvoused. Each
thread read the selected fields after that barrier. For a nonzero ticket, later work and completion
rendezvous kept the leader from selecting another generation until the workers had consumed the
command. For a zero ticket, threads executed `continue` with no rendezvous after reading the
decision. The leader could start a new selection and overwrite the same fields while a slower
thread was still reading the previous empty decision. That could mix dispatcher generations and
shift later collective phases.

The observed consequences were consistent with this violated invariant:

- A Racecheck run produced a result exactly equal to applying the correct SAXPY twice, despite
  correct host/device alpha bits and command pointers.
- A selected worker record previously captured two sequential output transitions at index 32
  under one leader ticket selection.
- A separate drain stall had the two CTA progress records on different dispatcher iterations and
  on opposite sides of the final retirement rendezvous while command completion was already
  published.

These were separate runs. The records do not claim that one exact physical index-32 failure and
one exact drain stall occurred in the same execution.

## Repair and invariant

The dispatcher now snapshots both decision fields once after the publication rendezvous. When the
snapshot is zero and not an exit, all participants perform an acknowledgment `grid.sync()` before
looping. This makes the zero decision's lifetime explicit: the leader cannot overwrite it until
every participant has consumed it. Nonzero work remains protected by the existing work-completion
barrier, and exit remains protected by the existing final grid barrier.

The focused 2-CTA/257-element Racecheck case passed 20 consecutive runs after the change, with
matching worker/output traces and both CTAs reaching retirement. The CPU oracle, completion ticket,
and kernel retirement remain separate checks. The earlier failing scenario is therefore no longer
reproduced in the requested bounded focused set, though finite repetitions do not prove absence of
all possible scheduling failures.

## Scope

The production change adds one grid rendezvous only to the idle zero-ticket polling path. It does
not change command-ring layout, publication atomics, mapped operation code, submission capacity,
worker count, or public APIs. Test-only diagnostics are bounded, compile only with
`CUDMGKRNL_TESTING`, and add no device barriers or sleeps.
