# Load2/3 per-layer Attention / MLP overlap

Experimental branch based on `integration/fp32-optimized@48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`.
The existing `exp/load23-overlap` diagnostic was merged, preserving its frozen
single-layer probe unchanged. That probe has not been run in this experiment.

The new opt-in solution forks after each Joined QKV/fc_in projection: one
stream executes the existing MLP activation and fc_out, while the capture
stream executes RoPE, Attention and out projection. The capture stream waits
for MLP before the original residual/next-LayerNorm, then the next layer begins.
Tensor stream lifetimes are recorded explicitly. Only exact Load2 and Load3
requests select overlap. Load1/4 keep their K16 paths; transitions invalidate
the old single-step Graph. The default submission entry is unchanged.

This differs from the earlier no-gain experiment that split a batch into two
independent streams. It is still a new full-model GPU concurrency candidate:
stream capture, dependencies, allocator behavior and performance must be tested
on the actual DCU; no server result is claimed.

## Frozen exploratory screen

`run.py` reuses accepted fc_out Triton cache and the accepted native extension.
It runs `tokens-A`, `tokens-B`, then `A1/B1/B2/A2` in fresh processes. Both
full-token stages and every measured request must match all four public
reference outputs exactly. No intermediate tensor equality is required. Each
benchmark stage runs four loads, one warmup and three timed requests each;
the reset and synchronized timing boundary matches the existing benchmark.
Identity, FP32, routing, Graph/KV progression, actual B4/B8 fc_out binaries,
no capture during timed generate and observed Inductor backend calls are checked.
The backend observer does not claim coverage of every possible compiler.

A positive pooled mean reduction for either changed load marks that load as
`SCREEN_CANDIDATE`; each load and both mirrors are reported. A mixed result
permits considering only the improving load. A small positive single-screen
result can be noise and is not a formal performance or integration result.
If neither changed load improves, this candidate is `NO_GAIN` and stops.
No automatic retry, sample selection or merge occurs.

Any later integration candidate must separately implement the selected load
scope and pass full Token, repeated lifecycle/same-capacity switching, Graph/KV,
compiler and four-load unprofiled performance checks against the then-current
integration. The result is not an official contest score.

## Local tests

`python load23_overlap_token/check_routes.py` checks route transitions and
stream dependency ordering using CPU fakes; `python
load23_overlap_token/check_review.py` verifies the offline Token and independent
per-load candidate rules on synthetic records. These do not execute a DCU Graph.
