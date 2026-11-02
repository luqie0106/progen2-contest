# Existing B1 projection: full-model validation

## Retained branch after full-model screen

User requested retaining `feat/graph-gemm-b1-only` after session
`graph-gemm-b1-20261102T230851` at b88fb0d. The sum of the four load means fell
from 9.141060469 s to 9.108872757 s: 32.187712 ms / 0.352122% less time.
B1 improved 2.156077%; B8 and both B4 loads had small mean regressions.
The frozen per-load decision remains **NO_GAIN**; no ABBA or integration merge.
Server summary reports full Token PASS. Evidence here is the pasted raw timings
and summary, independently recomputed locally; the archive/capture records have
not been independently inspected. This aggregate is not an official score.
Raw timings and the retention decision are saved in
`reports/graph-gemm-b1-only/20261102T230851.json`. Keep this as a separate optional
candidate; no additional tuning or hardware rerun is scheduled.

The following describes the original pre-execution delivery state.

Status: **NOT_TESTED** on DCU. Branch `feat/graph-gemm-b1-only` derives from
`79e016133bf82c3e414b00f6a9df59fa9fc323c5`; independent worktree
`/private/tmp/progen2-graph-gemm-b1-only`. Latest accepted integration/control
is still `3321e466a48562fc950f95c0ad7b91ebb06f97cc`, entry `cross_module_gemm`.
No integration/main or other worktree changes.

Only new inference change: `graph_gemm_b1_only/solution.py` delegates M1 decode
to the existing specialized projection, every other M to the original control.
Kernel, FP32 compiler flags, packed output layout, bias, weights and prefill are
unchanged. Reuse previous `graph-gemm-20261102T225037.tar`, SHA256
`8870a6702387cc25f7104946530b9cceb5e467921ebf4871aa03dc5794a128f2`.
The launcher checks the evidence SHA and unchanged reused inference sources;
it does not run any local GEMM gate, profiler, search or the 243 input tests.
The old combination remains NO_GAIN; B1's 9.22% local improvement is not a model win.

Actual capture observer wraps both called implementations only while constructing
the Graph. Each public shape must show 108 projection calls (three 27-layer warmups
plus one capture): B1 candidate = 108 specialized/0 control; B8 and both B4 candidate
shapes = 0 specialized/108 control. A uses control for all shapes. Counters are
removed after capture, saved outside measured generation, and checked offline.
The inherited observer also rejects measured recapture/KV address changes.

Use original Benchmark, independent control/candidate processes, warmup=1/repeat=2,
all four full public loads. Exact complete Tokens, finite final logits and Graph
progression are checked after each timed request. No separate duplicate full Token
pass. Raw strings and all samples are retained. Frozen screen unchanged: at least
one load >=2% reduction and no load regresses. Any failure stops, without tuning.
A positive screen automatically advances to authorized independent A1/B1/B2/A2,
warmup=3/repeat=5, every load >=1%, mirrored comparisons positive and max(B)<min(A).
No automatic merge. Outputs/partial failures and final `.tar` get 777 permissions
using the existing helper before packaging, under the server results root.

## Run once (Bash, exclusively reserved BW gfx936)

```bash
set -euo pipefail
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
base=/public/home/xdzs2026_b0651/results
work="$base/graph-gemm-b1-work-$(date +%Y%m%dT%H%M%S)"
git worktree add --detach "$work" origin/feat/graph-gemm-b1-only
cd "$work"
git status
git pull --ff-only origin feat/graph-gemm-b1-only
git rev-parse HEAD
test -z "$(git status --porcelain)"
ls -lh graph_gemm_b1_only/solution.py tools/graph_gemm_b1_common.py tools/run_graph_gemm.py
ln -s /root/progen2-contest/progen2/checkpoints/progen2-medium/pytorch_model.bin \
  progen2/checkpoints/progen2-medium/pytorch_model.bin
export PROGEN_QK_JOINT_ROPE=1 PROGEN_QKV_GROUPED=1
native=/public/home/xdzs2026_b0651/cross-module-gemm-99daa135/.cache/torch_extensions/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so
previous="$base/graph-gemm-20261102T225037.tar"
ls -lh "$native" "$previous"
out="$base/graph-gemm-b1-$(date +%Y%m%dT%H%M%S)"
python tools/check_graph_gemm_b1.py "$previous"
python -u tools/run_graph_gemm.py --native-so "$native" --exclusive-window \
  --b1-evidence "$previous" --out "$out"
python tools/run_graph_gemm.py --review "$out"
ls -lh "$out.tar"
```

Stop on failed status/pull/asset checks. No reset/stash/overwrite or automatic
retry. The original native binary is pinned to its already accepted SHA. If it
is missing, report that path; no implicit rebuild. Read only this round's output.
Local CPU fixtures verify dispatch, inherited generate and observer rejection of
an accidental B4 specialization; they are not actual capture/Token/DCU results.
