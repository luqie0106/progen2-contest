#!/usr/bin/env bash
# P0 diagnostics only: no tuning, algorithm selection, profiler or timing.
set -eu
case "${1:---inventory}" in
  --inventory) task_p0_mode=inventory ;;
  --verify) task_p0_mode=verify ;;
  *) printf '%s\n' 'usage: bash tools/run_fc_out_p0.sh [--inventory|--verify]' >&2; exit 2 ;;
esac
task_p0_repo=$(git rev-parse --show-toplevel)
cd "$task_p0_repo"
task_p0_base=40c8d8ce371e37bb5c37b641512bd47479d904ed
git merge-base --is-ancestor "$task_p0_base" HEAD || { printf '%s\n' 'HEAD does not descend from the validated baseline' >&2; exit 2; }
# Permit a diagnostics-only commit without weakening the runtime baseline check.
git diff --quiet "$task_p0_base" -- baseline progen2/models/progen rope_fp32_fused_mlp rope_fp32_fused rope_expanded rope_sdpa rope_cache attention_core mlp_fusion || { printf '%s\n' 'Runtime differs from baseline; stop without modifying it' >&2; exit 2; }
mkdir -p data/fc-out-p0
task_p0_run=$(mktemp -d "data/fc-out-p0/$task_p0_mode.XXXXXX")
git status --short > "$task_p0_run/git-status.txt"
git rev-parse HEAD > "$task_p0_run/git-head.txt"
printf '%s\n' "$task_p0_base" > "$task_p0_run/runtime-base.txt"
task_first_rc=0
task_second_rc=0
if [ "$task_p0_mode" = inventory ]; then
  python -B tools/fc_out_p0_inventory.py > "$task_p0_run/inventory.json" 2> "$task_p0_run/inventory.stderr" || task_first_rc=$?
  python -B tools/fc_out_p0_introspect.py > "$task_p0_run/introspection.json" 2> "$task_p0_run/introspection.stderr" || task_second_rc=$?
  printf 'inventory_exit=%s\nintrospection_exit=%s\n' "$task_first_rc" "$task_second_rc" > "$task_p0_run/exit-codes.txt"
else
  python -B tools/fc_out_p0_enumerate_types.py > "$task_p0_run/type-solutions.json" 2> "$task_p0_run/type-solutions.stderr" || task_first_rc=$?
  task_log_root="$(pwd -P)/$task_p0_run"
  # Exactly one default M=8 Linear, solely for source logs. No solution chosen.
  PYTORCH_TUNABLEOP_TUNING=0 ROCBLAS_LAYER=3 ROCBLAS_LOG_TRACE_PATH="$task_log_root/rocblas-trace.log" ROCBLAS_LOG_BENCH_PATH="$task_log_root/rocblas-bench.log" python -B tools/fc_out_p0_default_dispatch.py > "$task_p0_run/dispatch.json" 2> "$task_p0_run/dispatch.stderr" || task_second_rc=$?
  printf 'enumeration_exit=%s\ndispatch_exit=%s\n' "$task_first_rc" "$task_second_rc" > "$task_p0_run/exit-codes.txt"
fi
printf 'P0 output: %s/%s\n' "$(pwd -P)" "$task_p0_run"
cat "$task_p0_run/exit-codes.txt"
if [ "$task_first_rc" -ne 0 ] || [ "$task_second_rc" -ne 0 ]; then exit 1; fi
