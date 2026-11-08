# PASS 09 source grounded boundary inventory

Starting revision: `888b5d82f0a02853d0b681b8f2064c6e314028e7`.

## Actual resident path

1. `Runtime::submit_kernel_impl` validates the typed descriptor and bindings, resolves and pins buffers, reserves the next record/queue slot, encodes the command, and release publishes `ring->published`. H0 is immediately before this method's work. H1 is its return. H2 (the publication store) is inside H1; public APIs do not expose a separate timestamp for it.
2. The persistent dispatcher leader acquire loads `published` and selects the next ticket. PASS 09's D0 sample is taken after selection. The ticket is copied to the cooperative grid; D1 is sampled after that grid barrier. There is no separate device-to-host acknowledgement for command start.
3. The dispatcher loads the command and invokes the body. D2 is sampled immediately before its dispatch path. For Independent kernels each CTA runs its own strided portion.
4. D3 in this diagnostic implementation means CTA0/thread0 has completed its *own assigned loop*. It does not mean all CTAs have finished. D4 is sampled after the production cooperative grid barrier, which establishes all-CTA completion.
5. The leader release stores `completed`; D5 is sampled after the store, followed by the existing post-completion grid barrier. The diagnostic record is then written and release-published in the mapped fixed record slots.
6. `Runtime::observe_persistent` acquire loads `completed`, marks the submission complete, releases its retained buffer references and removes it from the host queue. `wait()` polls this path, querying the stream and applying its configured sleep policy. H3 (observation) and H4 (retirement) happen within the same locked runtime operation and cannot be separated through the public API.
7. `begin_epoch` allocates the mapped ring and cooperatively launches the dispatcher, waiting for its ready state. `drain_epoch` release-publishes stop, polls the stopped state, synchronizes the stream, observes remaining completions, checks published/completed equality and emptiness, then frees the ring.

## Synchronization primitives confirmed in source

- Host publication: system-scope release atomic on `published`; device observation uses system-scope acquire load.
- Stop request/state: system-scope release/acquire atomics.
- Cooperative grid barriers: one after ticket selection, one after work before completion publication, and one after completion publication before the next iteration. The empty/no-command path also traverses its production grid barrier.
- Completion: leader system-scope release store to `completed`; host system-scope acquire load.
- SumFloat collective: CTA partials use system-scope release atomic addition; a cooperative grid barrier precedes leader acquire loads/reduction. This is additional to the common dispatcher synchronization.
- Host observation: polling of mapped completion state, `cudaStreamQuery`, and fixed/adaptive host sleeps. Epoch startup/drain use host polling and stream synchronization.
- Ordinary launch: CUDA stream launch and ordinary completion observation; no resident grid barriers.

There is no per-command CUDA event, device acknowledgement field, or production device timestamp. H2 cannot be isolated from host admission return; H3 cannot be separated from H4; host and device clocks are never subtracted.

## Diagnostic samples

Six leader-lane `%globaltimer` samples record: ticket selection, post-broadcast barrier, post-command-load, CTA0 lane-loop end, post-work grid barrier, and post-completion release store. The final timestamp is before the existing trailing grid barrier; record publication follows that barrier. This intentionally leaves whole-grid body completion folded into the tail/barrier interval instead of adding per-CTA records or new synchronization. See [timing methodology](timing-methodology.md).
