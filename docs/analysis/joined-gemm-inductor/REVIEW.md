> Final update: four-load BW formal ABBA PASS; POSITIVE_CANDIDATE. See FINAL.md. Historical blocked/NO_GAIN statements below are superseded by subsequent server evidence.

# Independent review / reproducible rerun

Final state for this delivery: **ENVIRONMENT_BLOCKED**. This Windows machine has no configured BW endpoint (no SSH config; known_hosts contains GitHub only). No new BW measurement, Graph pass, full-token pass, generation screen or ABBA is claimed. The existing draft remains unpromoted.

## Critical review of inherited commits

Reviewed remote head `6b2a19b6e2941233252f5e0ef9af349a4cb45a28`, including `9ea8611`, `a49b2c2`, `ceaaa50`.

1. Old weight construction loaded the raw checkpoint, omitting grouped-QKV row permutation. New screen instantiates the actual cross-module control and takes its `_joined_weights[0]`. A short eager generation captures layer-0 normalized decode input for each M, outside timing; no random surrogate.
2. `cfg.allow_tf32` is absent from upstream Torch 2.4.1. Reading it before disabling cudagraphs under one broad except can skip the latter entirely. `mode=max-autotune` also supplies its own options. New code queries the installed config and mode preset, explicitly preserves max-autotune and disables internal cudagraphs via compile options, uses fullgraph/static specialization, and enables supported same-precision controls. Vendor-supported keys/defaults and requested effective options are saved. Vendor verification remains required.
3. Earlier event timing includes dispatch starvation and does not establish a Full-step Graph regression. Both paths now get outer Graph capture/replay and alternating AB/BA replay event samples, saved without aggregation loss. Compilation and all warmups precede measurement. Capture exceptions remain visible.
4. Previous numerical function erased original output strides before reporting them. New output preserves both layouts and adds a diagnostic allclose flag. This tolerance is a local diagnostic only, never a full-token acceptance criterion.
5. No source raw JSON/logs were committed with the inherited BW summary. The reported 116/112/114 us vs 416/413/406 us, ~62 us autotune winner and capture failures are **inherited secondary evidence**, not independently verified raw results. The 350 us host decomposition is not demonstrated by those event measurements. Do not close NO_GAIN from that evidence.

## Actual execution contract

Frozen integration head is `3321e46`; inherited experiment changes only four files relative to it. `cross_module_gemm.solution.Solution._step` rewrites the frozen full-step method to call `_joined_projection`; the draft override is therefore reachable. Per layer: FP32 x [M,1,1536]; grouped, contiguous weight [10752,1536] stride [1536,1]; F.linear without bias; raw output [M,1,10752]. QKV is a view of its first 4608 columns, sharing output storage. MLP tail is sliced then added to bias [6144], producing a separate tensor. No GEMM out= buffer is provided. There is no input packing in project; grouping/cat occur during construction. Attention/RoPE/KV/other GEMMs are untouched.

## Server run

Run exclusively on an idle BW; no automatic GPU occupancy claim is made. In a server clone with the existing checkpoint files:

```bash
git fetch origin
git switch codex/joined-gemm-inductor-review
bash tools/run_joined_inductor_screen.sh
```

For a fresh worktree, link the missing checkpoint files individually from the existing clone as described in the inherited README. Output directory is printed by the script; optionally pass it as argument. `result.json`, `run.log`, `commit.txt`, generated code/debug and cache form the raw evidence. Read actual profiler names AND generated wrapper before concluding Triton selection or ATen fallback; an empty profiler name set is inconclusive. Wrapper casts/copies and additional kernels must be inspected for layout/precision changes; total call/replay measurements already include them. No separate conversion-only timing is claimed. Inspect config snapshot and autotune log rather than assuming upstream matches DAS.

## Frozen continuation gates

Only consider integration after repeatable positive replay savings, finite local outputs and successful replay comparison. One positive noisy median is a candidate for review, not a promotion. Estimate 27 * (G-1) * saved_us for each load, explicitly as theory; a single-layer hot-weight screen cannot represent full-model weight traffic.

Then run draft Full-step capture/replay, four official FULL token checks (not only local allclose), and two independent process pairs on the most promising official load. Frozen generation gate: both pairs show lower candidate time and pooled median improves >=1%, with identical tokens and no capture/recompile errors. Failure => NO_GAIN; no formal ABBA. Pass => existing four-load formal ABBA, per-load medians and raw records, no automatic merge. No full-token or full-generation runner is claimed to have been executed here. Do not enable draft solution from local screen status alone.

Local checks: Python syntax compilation and diff whitespace; installed local Torch introspection recorded in this chat. Target DAS/HIP checks require server execution.

Upstream reference: https://github.com/pytorch/pytorch/blob/v2.4.1/torch/_inductor/config.py and torch/__init__.py. Actual vendor runtime snapshot has precedence.
