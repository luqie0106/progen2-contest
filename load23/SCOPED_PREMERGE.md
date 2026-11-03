# Scoped Joined: independent new candidate

Latest user decision (2026-11-03): merge authorization is limited to Load2/3;
Load1/4 retain the integrated paths. See [MERGE_SCOPE_DECISION.md](MERGE_SCOPE_DECISION.md).
The current candidate still enables Joined for Load4 and is not ready for an
unchanged whole-candidate merge. This decision does not relabel its NO-GO.

This is a new candidate, not a retry or PASS relabeling of `2329915`.
The original combination's 1.226014% Load1 C1/T1 regression and NO-GO remain.
Attention-only and the original combination entries remain unchanged.

## Computation boundary

`load23_scoped/solution.py` inherits the existing Attention-only candidate.
Its `_allocate` binds one of the two existing projection methods before capture:

| Batch/capacity | Projection | Attention |
|---|---|---|
| B8/288 | unchanged ordinary F168 | existing effective-length Tile128 |
| B4/544, B4/576 | unchanged ordinary F168 | integrated long-KV Tile128 |
| B1 and every other shape | original integrated Inductor projection | Attention-only's existing dispatch |

There is no projection-dispatch conditional inside `_step`, no new per-token
host decision, kernel, weight copy, explicit synchronization or CPU token return.
The extra bound-method selection occurs once in each request's allocation path.
Same-shape requests rebind the method but keep the existing captured graph/KV.

The supported shape list is intentionally narrower than all B4/B8 requests.
Earlier real-input microbenchmarks suggested differing B1/B4/B8 gains, but do
not establish batch size as the cause or prove gains for every B4/B8 workload.
Identical batch/capacity with other prefix/generation splits is not an all-input
numerical proof either. This routing is a hypothesis requiring new validation.
Restoring B1's original projection does not guarantee its measured mirrors pass.

## New validation, unchanged performance gates

`python load23/confirm.py --candidate scoped` runs A=original, T=Attention-only,
C=new scoped candidate. All full public Tokens, five-request lifecycle and
Graph/KV/compilation/runtime checks run anew, then A1/T1/C1/C2/T2/A2, with the
same four loads, 3 warmups, 5 measured calls, all valid samples and exact original
numeric performance gates. The original policy file and old review mode are
unchanged. A separate policy identifies this candidate but does not relax any
threshold. No old candidate PASS is inherited. Reuse applies only to unchanged
operator-kernel evidence and verified runtime identities.

The worker verifies the actual bound projection for every request, observes
public-shape routing at capture, and saves `scoped-routes.json`. CPU tests cover
B1 fallbacks, all three supported shapes, unsupported B4/B8 shapes, repeated
same-shape calls and shape switches. These tests do not execute GPU kernels.

## Engineering measurements

All six performance workers collect `engineering.json` after all benchmark
timers have finished. It records process-lifetime peak allocated/reserved bytes,
including initialization/compilation/capture; this is not generation-only peak
memory and does not change/reset allocator statistics during measurement.

It also records 21 samples of 1000 warmed `_allocate` calls on the last request
shape, verifies KV pointers stay fixed, and reports nanoseconds per call. Compare
C with T/A to assess host preparation overhead including test observers; these
numbers are not per-token replay cost or isolated branch latency. The unchanged
six-process performance experiment measures the actual end-to-end consequence.
Device clock/thermal/power/exclusive-state telemetry is still not collected.

Even SCOPED_PERFORMANCE_CONFIRMED means the frozen performance/numeric checks
passed, not automatic engineering acceptance or Merge. Peak-memory and overhead
observations require review. Any failed mirror, numerical gate or runtime drift
stops promotion. There is no automatic retry, push or merge.

Offline review:
`python load23/confirm.py --candidate scoped --review /absolute/extracted/run`.
