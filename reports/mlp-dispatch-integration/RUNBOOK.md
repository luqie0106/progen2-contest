# Frozen integration ABCCBA

Remote DAG inspected after fetch on 2026-11-01. Control integration is
`6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`. Its first-parent history already
contains joint QK RoPE merge `677a2d8`, grouped QKV merge `11e27f8`, Attention
layout/RoPE merge `a18923e`, and custom GELU merge `48777bc`.
Joint QK is therefore **included**, not an additional unmerged candidate.

`exp/mlp-dispatch-integration` starts at that integration and merges
`feat/mlp-block-dispatch@b526f9b50392413724114892d0868e5da9cd48c7`
with a real two-parent merge. No cherry-pick or file-copy integration.
No changes to main, integration, frozen native solutions or phase dispatch.
All original archives, Gate2 R0 FAILURE / R1 PASS and full-model01 ABBA remain.
They are prerequisites/history, not measurements of this new combination.

| Side | Entry | Meaning |
|---|---|---|
| A | baseline | Original FP32 reference |
| B | qk_joint_rope | Current integration, including grouped QKV, joint RoPE, custom GELU |
| C | mlp_block_dispatch | Same integration plus frozen native block-local MLP dispatch |

Preflight checks both pinned commits are ancestors, the candidate implementation
matches its frozen version, and all B model paths are byte-identical to the
pinned integration. No new submission wrapper is needed: the candidate already
inherits `qk_joint_rope`. Same-process audits check all 27 installed optimized
Attention/GELU paths and C's native LinearPlan bindings before generation.

One session first executes three fresh token-only processes over all four public
loads and full generation lengths. Any sequence mismatch stops before timing.
Next come six fresh full-model processes in A1 B1 C1 C2 B2 A2 order. Each uses
the unchanged benchmark with three warmups and five measured requests per load.
Output observation/validation occurs outside the timer. No profiling or retries.
There are 120 measured requests; this is diagnostic benchmark evidence, not an
official contest score. Full outputs and synchronized raw timings are retained.

Preregistered incremental rule, following the existing joint-QK/MLP rule:
all four loads must satisfy C1 mean < B1 mean, C2 mean < B2 mean and
max(all ten C samples) < min(all ten B samples). This also rejects any per-load
mean regression. No post-hoc outlier deletion, bootstrap significance or minimum
percentage claim. The frozen raw report retains a ratio of sums of load means
as a diagnostic only; it is not the contest scoring rule or ranking criterion.
Present B/A, C/A and C/B per load. Official performance points are the sum of four
independent `10 * eligible_field_best_time_i / team_time_i` scores (see
`docs/SUBMISSION.md`). Do not substitute original baseline time or the minimum
ABCCBA sample for the field-best time. Field-best times and official evaluator
timings are needed for actual points. For the same reference, per-load C/B score
ratio is B_time/C_time. Only C/B determines incremental candidate status. Even
PERFORMANCE_CANDIDATE requires a separate merge review.

Runtime, model/tokenizer hashes, native library hashes, source identity, complete
outputs, raw JSON, logs and manifest are saved. Offline review requires the exact
session directory and rejects changed environment/assets, reordered/incomplete
processes, failed token checks and modified evidence. Dynamic libraries may load
during generation; post-run environment snapshots are compared across all nine
processes. Pre-run snapshots are retained as context.

## Server run

Run in an idle DCU session. Existing dirty changes are preserved and checked;
do not reset or stash to bypass a failure. If checkout/pull fails, stop there.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/mlp-dispatch-integration
git pull --ff-only origin exp/mlp-dispatch-integration
git log --graph --oneline -6
ls -lh tools/mlp_integration_abccba.py tools/check_mlp_integration_abccba.py
python tools/check_mlp_integration_abccba.py

RUN_DIR="results/mlp-dispatch-integration/abccba-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$(dirname "$RUN_DIR")"
# Keep the orchestrator log outside RUN_DIR, whose exact contents are hashed.
set -o pipefail
python -u tools/mlp_integration_abccba.py run --out "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
python tools/mlp_integration_abccba.py review --out "$RUN_DIR" > "${RUN_DIR}.offline-review.json"
cat "${RUN_DIR}.offline-review.json"
python tools/report_mlp_integration_abccba.py --out "$RUN_DIR" > "${RUN_DIR}.per-load.md"
cat "${RUN_DIR}.per-load.md"
tar -czf "${RUN_DIR}.tar.gz" "$RUN_DIR" "${RUN_DIR}.log" "${RUN_DIR}.offline-review.json"
```

Preserve failed runs and logs; do not overwrite/retry or choose a prior result.
Local checks are CPU synthetic evidence only. Real DCU token gate, ABCCBA and
offline review remain NOT_RUN until this server session completes.
