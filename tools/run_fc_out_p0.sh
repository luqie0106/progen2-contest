#!/usr/bin/env bash
# Diagnostics only: fixed-solution routing is opt-in; no search, profiler or timing.
set -eu
case "${1:---inventory}" in
  --inventory) task_p0_mode=inventory ;;
  --verify) task_p0_mode=verify ;;
  --tunable)
    [ "$#" -eq 2 ] || { printf '%s\n' 'usage: --tunable <native-api-control-run>' >&2; exit 2; }
    task_p0_mode=tunable-control
    task_native_proof=$2
    ;;
  --isolation)
    [ "$#" -eq 3 ] || { printf '%s\n' 'usage: --isolation <native-api-control-run> <passed-tunable-run>' >&2; exit 2; }
    task_p0_mode=module-isolation
    task_native_proof=$2
    task_route_proof=$3
    ;;
  --model)
    [ "$#" -eq 2 ] || { printf '%s\n' 'usage: --model <passed-module-isolation-run>' >&2; exit 2; }
    task_p0_mode=model-check
    task_route_proof=$2
    ;;
  --model-all)
    [ "$#" -eq 3 ] || { printf '%s\n' 'usage: --model-all <passed-module-isolation-run> <passed-single-layer-model-run>' >&2; exit 2; }
    task_p0_mode=model-all-check
    task_route_proof=$2
    task_single_layer_proof=$3
    ;;
  *) printf '%s\n' 'usage: bash tools/run_fc_out_p0.sh [--inventory|--verify|--tunable <native-run>|--isolation <native-run> <passed-tunable-run>|--model <passed-isolation-run>|--model-all <passed-isolation-run> <passed-single-layer-model-run>]' >&2; exit 2 ;;
esac
task_p0_repo=$(git rev-parse --show-toplevel)
cd "$task_p0_repo"
task_p0_base=40c8d8ce371e37bb5c37b641512bd47479d904ed
git merge-base --is-ancestor "$task_p0_base" HEAD || { printf '%s\n' 'HEAD does not descend from the validated baseline' >&2; exit 2; }
# Permit a diagnostics-only commit without weakening the runtime baseline check.
git diff --quiet "$task_p0_base" -- baseline progen2/models/progen rope_fp32_fused_mlp rope_fp32_fused rope_expanded rope_sdpa rope_cache attention_core mlp_fusion || { printf '%s\n' 'Runtime differs from baseline; stop without modifying it' >&2; exit 2; }
if [ "$task_p0_mode" = tunable-control ] || [ "$task_p0_mode" = module-isolation ]; then
  [ -f "$task_native_proof/check/result.json" ] || { printf 'Missing native proof: %s\n' "$task_native_proof/check/result.json" >&2; exit 2; }
  [ -f tools/fc_out_tunable_check.py ] || { printf '%s\n' 'Missing tools/fc_out_tunable_check.py' >&2; exit 2; }
fi
if [ "$task_p0_mode" = module-isolation ] || [ "$task_p0_mode" = model-check ] || [ "$task_p0_mode" = model-all-check ]; then
  [ -f "$task_route_proof/check/result.json" ] || { printf 'Missing Tunable proof: %s\n' "$task_route_proof/check/result.json" >&2; exit 2; }
fi
if [ "$task_p0_mode" = model-check ] || [ "$task_p0_mode" = model-all-check ]; then
  [ -f tools/fc_out_model_check.py ] || { printf '%s\n' 'Missing tools/fc_out_model_check.py' >&2; exit 2; }
fi
if [ "$task_p0_mode" = model-all-check ]; then
  [ -f "$task_single_layer_proof/check/result.json" ] || { printf 'Missing single-layer proof: %s\n' "$task_single_layer_proof/check/result.json" >&2; exit 2; }
fi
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
elif [ "$task_p0_mode" = verify ]; then
  python -B tools/fc_out_p0_enumerate_types.py > "$task_p0_run/type-solutions.json" 2> "$task_p0_run/type-solutions.stderr" || task_first_rc=$?
  task_log_root="$(pwd -P)/$task_p0_run"
  # Exactly one default M=8 Linear, solely for source logs. No solution chosen.
  PYTORCH_TUNABLEOP_TUNING=0 ROCBLAS_LAYER=3 ROCBLAS_LOG_TRACE_PATH="$task_log_root/rocblas-trace.log" ROCBLAS_LOG_BENCH_PATH="$task_log_root/rocblas-bench.log" python -B tools/fc_out_p0_default_dispatch.py > "$task_p0_run/dispatch.json" 2> "$task_p0_run/dispatch.stderr" || task_second_rc=$?
  printf 'enumeration_exit=%s\ndispatch_exit=%s\n' "$task_first_rc" "$task_second_rc" > "$task_p0_run/exit-codes.txt"
else
  task_log_root="$(pwd -P)/$task_p0_run"
  task_probe_script=tools/fc_out_tunable_check.py
  if [ "$task_p0_mode" = model-check ] || [ "$task_p0_mode" = model-all-check ]; then
    task_probe_script=tools/fc_out_model_check.py
    task_probe_args=(--isolation-proof "$task_route_proof")
    if [ "$task_p0_mode" = model-all-check ]; then task_probe_args+=(--all-fc-out-proof "$task_single_layer_proof"); fi
  else
    task_probe_args=(--api-control-run "$task_native_proof")
    if [ "$task_p0_mode" = module-isolation ]; then task_probe_args+=(--isolation-proof "$task_route_proof"); fi
  fi
  if [ "$task_p0_mode" = model-check ] || [ "$task_p0_mode" = model-all-check ]; then
    printf 'Model diagnostic running: %s\n' "$task_log_root"
  fi
  PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_ROCBLAS_ENABLED=1 PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0 PYTORCH_TUNABLEOP_FILENAME="$task_log_root/check/bootstrap.csv" ROCBLAS_LAYER=3 ROCBLAS_LOG_TRACE_PATH="$task_log_root/rocblas-trace.log" ROCBLAS_LOG_BENCH_PATH="$task_log_root/rocblas-bench.log" python -B "$task_probe_script" "${task_probe_args[@]}" --out "$task_p0_run/check" > "$task_p0_run/check.stdout" 2> "$task_p0_run/check.stderr" || task_first_rc=$?
  printf 'probe_exit=%s\n' "$task_first_rc" > "$task_p0_run/exit-codes.txt"
  if [ "$task_first_rc" -eq 0 ]; then
    python -B "$task_probe_script" --review-run "$task_p0_run" > "$task_p0_run/review.stdout" 2> "$task_p0_run/review.stderr" || task_second_rc=$?
    printf 'review_exit=%s\n' "$task_second_rc" >> "$task_p0_run/exit-codes.txt"
  fi
fi
printf 'P0 output: %s/%s\n' "$(pwd -P)" "$task_p0_run"
cat "$task_p0_run/exit-codes.txt"
if [ "$task_first_rc" -ne 0 ] || [ "$task_second_rc" -ne 0 ]; then exit 1; fi
