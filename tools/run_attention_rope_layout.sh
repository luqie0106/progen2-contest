#!/usr/bin/env bash
# Run on HIP only after this feature branch is explicitly synchronized.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$(git branch --show-current)" in
    codex/attention-rope-layout|exp/fp32-attention-rope|integration/fp32-optimized) ;;
    *) echo "Run on codex/attention-rope-layout, exp/fp32-attention-rope or integration/fp32-optimized"; exit 1 ;;
esac
mkdir -p data/attention-rope-layout
run=$(mktemp -d "$PWD/data/attention-rope-layout/pair.XXXXXX")
echo "Results: $run"
git rev-parse HEAD > "$run/commit.txt"
git status --short --branch > "$run/git-status.txt"
export PROGEN_ATTENTION_BACKEND=sdpa-math PROGEN_QKV_LAYOUT=native
export PROGEN_MLP_VARIANT=custom-gelu PROGEN_MLP_DTYPE=float32
python tools/check_attention_rope_layout.py --device cuda:0 --artifacts "$run/artifacts" > "$run/kernel.log" 2>&1
python tools/diagnose_precision.py --reference rope_fp32_fused_mlp --submission attention_rope_layout --output-root "$run/precision" > "$run/precision.log" 2>&1
for folder in "$run/precision"/*; do
    python tools/check_precision_diagnostics.py "$folder" >> "$run/precision-check.log" 2>&1
done
python -c 'import json,pathlib,sys; rows=list(pathlib.Path(sys.argv[1]).glob("*/summary.json")); assert len(rows)==1; assert json.loads(rows[0].read_text())["all_exact"], "Token mismatch"' "$run/precision"
for stage in A1 B1 B2 A2; do
    entry=rope_fp32_fused_mlp
    if [[ "$stage" == B* ]]; then entry=attention_rope_layout; fi
    python tools/benchmark_inference.py --submission "$entry" --device cuda:0 --warmup 3 --repeat 5 --output-root "$run/$stage" > "$run/$stage.log" 2>&1
done
python -c 'import json,pathlib,sys; files=list(pathlib.Path(sys.argv[1]).glob("[AB][12]/*/result.json")); assert len(files)==4; data=[json.loads(p.read_text()) for p in files]; assert all(d["status"]=="completed" and len(d["loads"])==4 and all(len(l["runs"])==5 and all(r["exact_match"] for r in l["runs"]) for l in d["loads"]) for d in data), "Benchmark incomplete or Token mismatch"' "$run"
echo "Completed; review precision all_exact and ALL benchmark consistency fields before acceptance: $run"
