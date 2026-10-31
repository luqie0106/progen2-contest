#!/usr/bin/env bash
# Fixed-solution performance screen only; never expand token count or search.
set -eu
[ "$#" -eq 1 ] || { printf '%s\n' 'usage: bash tools/run_fc_out_perf_screen.sh <passed-model-all-check-run>' >&2; exit 2; }
task_perf_proof=$1
task_perf_repo=$(git rev-parse --show-toplevel)
cd "$task_perf_repo"
[ "$(git branch --show-current)" = codex/fc-out-perf-screen ] || { printf '%s\n' 'Expected isolated codex/fc-out-perf-screen branch' >&2; exit 2; }
task_perf_base=a61cbe700e8358e0f0a050cd69d5f1533639b791
git merge-base --is-ancestor "$task_perf_base" HEAD
git diff --quiet "$task_perf_base" -- baseline progen2/models/progen public_test.py tools/benchmark_inference.py tools/diagnose_precision.py tools/fc_out_model_check.py tools/fc_out_tunable_check.py tools/fc_out_solution_check.py rope_fp32_fused_mlp rope_fp32_fused rope_expanded rope_sdpa rope_cache attention_core mlp_fusion || { printf '%s\n' 'Runtime or prior P0 diagnostic differs from validated base; stop' >&2; exit 2; }
[ -f "$task_perf_proof/check/real_target.pt" ] || { printf 'Missing real capture: %s\n' "$task_perf_proof/check/real_target.pt" >&2; exit 2; }
mkdir -p data/fc-out-perf
task_perf_run=$(mktemp -d data/fc-out-perf/screen.XXXXXX)
printf 'This run: %s/%s\n' "$(pwd -P)" "$task_perf_run"
python -B tools/fc_out_perf_screen.py --run "$task_perf_run" --proof "$task_perf_proof" --blocks 12 --micro-inner 16 --warmup 3
# Pure offline recheck, explicitly on this run (no "latest result" lookup).
python -B tools/fc_out_perf_screen.py --run "$task_perf_run" --summarize
