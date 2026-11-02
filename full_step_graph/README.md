# Full-step Decode Graph experiment

Branch: `feat/full-step-decode-graph`, based on the frozen current combination
`exp/mlp-dispatch-integration@b00fb93`. No other feature branch is merged here.
This is new feature development, not promotion to integration/main. The supplied
v4 informed the full-step capture design; its implementation is not copied into
this entry. Existing baseline/public tester/benchmark, joint-QK kernels, native
solutions and phase dispatch remain byte-identical to the base.

## Actual execution

| Side | Entry | Path |
|---|---|---|
| A | mlp_block_dispatch | Frozen current combination, dynamic KV and ordinary model dispatch |
| B | full_step_eager | New direct full-step body, static KV and device position, eager submission |
| C | full_step_graph | Exactly B's step body captured once and replayed per generated Token |

All entries load FP32 public weights. B/C inherit the current installed model,
including grouped QKV row layout, device-built expanded RoPE tables, custom GELU
and 54 frozen native MLP LinearPlan bindings. Prefill runs that installed model's
unchanged forward. Its real KV is copied to the static Decode buffers.

Decode directly executes all 27 blocks. A small Triton adapter loads the position
from a device scalar then calls the original joint-QK arithmetic body with its
original no-contraction launch options. No CPU sin/cos replacement. Attention is
forced to existing math SDPA, but now spans fixed capacity with a device boolean
mask excluding future positions. Native MLP uses the existing prebound decode
callables; GEMMs are not merged or retuned. Logits, greedy 20-letter selection,
output writes, KV writes and position/counter increments are inside the same
step. Graph is submitted once per Decode step, not once per layer; it is not one
fused Kernel. Capture failure raises, without automatic fallback or retry.

Fixed-capacity Attention changes matrix/softmax extent. Matching FP32 types and
reusing arithmetic does not prove identical logits. A prior single-layer Graph
experiment on `feat/hip-graph-decode` reported numerical-envelope failure; this
new experiment does not reverse that STOP or claim that envelope passed.
Full public Tokens are a required screen here, not a full-model bitwise proof.

## Timing boundary, checked against project documents

Read `docs/INTERFACE.md` sections 5–6, `docs/BASELINE.md` section 6,
`docs/SUBMISSION.md` section 5 and `docs/赛题说明.docx` section 八.

| Work | When | Reason |
|---|---|---|
| Public model loading; grouped weight preparation; native extension build/plans | Constructor | Model and input-independent preparation are outside the timer |
| Device RoPE tables, scalar scales, amino-acid ID/character mapping | Constructor | Depend only on model/tokenizer |
| KV/input/output/mask capacity allocation | First request of each shape, during prescribed warmup | Capacity/addresses depend on shape, not input contents |
| Triton warmup and full-step capture with dummy zero input | Same prescribed warmup | Compiled operators and generic captured work can persist |
| Previous request's KV/input/output/mask/counters cleared | reset, outside timer when tester calls it | Clears old state; never computes the next request |
| Same clearing if caller omitted reset | generate, inside timer | Request independence cannot depend on caller behavior |
| Current input validation/encoding, input transfer, real Prefill, prefill-KV copy, first Token | generate, inside timer | Input-dependent computation cannot be hoisted |
| Actual Decode replay, token writes, device-to-host output and string conversion | generate, inside timer | Required complete generated result |

After an external reset, the same buffers are not cleared twice. A dirty-buffer
flag only skips clearing already-clean memory; it never skips current Prefill or
reuses an input-dependent result. Every measured request is checked to have the
same capture count as its immediately preceding warmup. No measured recapture
is accepted. Request encoding and Prefill are never performed in reset/init.

## Frozen validation

1. Fresh A/B/C processes each generate all four full public outputs and require
   100% matches. Failures preserve evidence and stop before benchmarking.
2. C also bit-checks the device-position RoPE adapter against current joint-QK at
   5 positions including the context edge, B1/B4/B8, eager and Graph (30 checks).
3. Five extra 8-Token lifecycle requests: public A, alternate contents at the same
   shape, A again, B8, A again, with no caller reset. Compare all B/C outputs to
   current A. Check same-shape pointers, capture reuse, shape recapture, device
   counter/position/visible-prefix progression and all 54 FP32 KV storages.
4. Only after the gates pass, run A1 B1 C1 C2 B2 A2 as six independent processes.
   Each uses unchanged `tools/benchmark_inference.py`: three warmups and five
   measured complete requests per public load. Record all outputs after timers.
5. Report C/A (increment over current combination) and C/B (Graph increment over
   the same static step) per load. For every load, both mirrored C process means
   must be faster and max(all ten C samples) below min(all ten control samples),
   against both A and B. Otherwise no performance-candidate promotion. No outlier
   deletion, retries, summed-load scoring or automatic merge.

Official performance points are a sum of four independent
`10 * field_best_time_i / team_time_i`; field-best times are unavailable. The
report only gives per-load diagnostic reductions and relative score factors.
The benchmark is repeated diagnostic evidence, not an official contest record.

Evidence includes source/worktree identity before/after, raw benchmark JSON,
complete outputs, runtime model/tokenizer/library hashes, environments,
commands, logs, per-request progression and a full-file hash manifest. Offline
review recomputes gates from those artifacts. Python replay calls plus device
progression are recorded; no Profiler is run and no `hipGraphLaunch` API trace
claim is made. Final-logit differences between B/C are descriptive, not a
bitwise or numerical-envelope acceptance claim.

## Server run

Use an idle DCU. If status/switch/pull reports a conflict, stop and preserve it.
No reset/stash/overwrite. Output must be a new exact session directory.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/full-step-decode-graph
git pull --ff-only origin feat/full-step-decode-graph
git log -1 --oneline
ls -lh full_step_graph/solution.py full_step_graph/kernel.py tools/run_full_step_graph.py tools/review_full_step_graph.py
python tools/check_full_step_graph.py --cpu-tensors

RUN_DIR="results/full-step-graph/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$(dirname "$RUN_DIR")"
set -o pipefail
python -u tools/run_full_step_graph.py --out "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
python tools/review_full_step_graph.py "$RUN_DIR" > "${RUN_DIR}.offline-review.json"
cat "${RUN_DIR}.offline-review.json"
tar -czf "${RUN_DIR}.tar.gz" "$RUN_DIR" "${RUN_DIR}.log" "${RUN_DIR}.offline-review.json"
```

Hardware token/kernel/lifecycle gates and ABCCBA remain NOT_RUN locally. Local
policy/CPU-toy checks do not validate HIP, native plans, Triton or device timing.
This branch does not modify submission or approve integration/main promotion.
