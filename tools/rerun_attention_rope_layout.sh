#!/usr/bin/env bash
# Foreground, profiler-free ABBA repeat; no job-control operations.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$(git branch --show-current)" in
    codex/attention-rope-layout|exp/fp32-attention-rope|integration/fp32-optimized) ;;
    *) echo "Run on codex/attention-rope-layout, exp/fp32-attention-rope or integration/fp32-optimized"; exit 1 ;;
esac
# Verify all runtime code and fixed inputs still match the validated candidate.
git diff --exit-code 4605031 -- attention_rope_layout/__init__.py attention_rope_layout/core.py attention_rope_layout/kernel.py attention_rope_layout/solution.py attention_core rope_cache rope_expanded rope_fp32_fused rope_fp32_fused_mlp mlp_fusion baseline progen2/models public_test.py public_test_data
mkdir -p data/attention-rope-layout
run=$(mktemp -d "$PWD/data/attention-rope-layout/repeat.XXXXXX")
echo "Results: $run"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/exit-code.txt"; date --iso-8601=seconds > "$run/finished.txt"; echo "Exit=$rc Results: $run"' EXIT
snapshot() {
    date --iso-8601=seconds
    ps -eo user,pid,ppid,pgid,stat,lstart,etime,args
}
snapshot > "$run/processes-before.txt"
# Include stopped Python tasks: do not filter by Running state.
if ps -eo pid=,comm=,args= | awk '$2 ~ /^python/ && /benchmark_inference|diagnose_precision|profile_inference|check_attention_rope_layout|public_test/ {print; found=1} END {exit !found}'; then
    echo "Related Python tasks exist; inspect processes-before.txt before restarting. No tasks killed."
    exit 1
fi
if ps -eo pid=,stat=,args= | awk '$2 ~ /T/ && /run_attention_rope_layout|rerun_attention_rope_layout|benchmark_inference|diagnose_precision/ {print; found=1} END {exit !found}'; then
    echo "Stopped related jobs exist; inspect before restarting. No jobs resumed or killed."
    exit 1
fi
git rev-parse HEAD > "$run/commit.txt"
git status --short --branch > "$run/git-status.txt"
export PROGEN_ATTENTION_BACKEND=sdpa-math PROGEN_QKV_LAYOUT=native
export PROGEN_MLP_VARIANT=custom-gelu PROGEN_MLP_DTYPE=float32
for stage in A1 B1 B2 A2; do
    entry=rope_fp32_fused_mlp
    if [[ "$stage" == B* ]]; then entry=attention_rope_layout; fi
    snapshot > "$run/$stage-processes-before.txt"
    echo "STAGE_BEGIN $stage $(date --iso-8601=seconds)"
    python -u tools/benchmark_inference.py --submission "$entry" --device cuda:0 --warmup 3 --repeat 5 --measurement-timestamps --output-root "$run/$stage" 2>&1 | tee "$run/$stage.log"
    snapshot > "$run/$stage-processes-after.txt"
    echo "STAGE_END $stage $(date --iso-8601=seconds)"
done
python - "$run" <<'PYCHECK'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
files = list(root.glob('[AB][12]/*/result.json'))
assert len(files) == 4
for p in files:
    d = json.loads(p.read_text())
    assert d['status'] == 'completed' and len(d['loads']) == 4
    for load in d['loads']:
        assert len(load['runs']) == 5
        for r in load['runs']:
            assert r['exact_match'] and r['same'] == r['total']
            assert r['pid'] > 0 and r['started_utc'] <= r['finished_utc']
print('PASS: all 80 measurements completed with matching Tokens and UTC boundaries')
PYCHECK
snapshot > "$run/processes-after.txt"
python tools/check_attention_rope_abba.py "$run"
echo "Completed: $run"
