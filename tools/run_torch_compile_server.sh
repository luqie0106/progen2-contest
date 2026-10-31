#!/usr/bin/env bash
# Manual server entrypoint. No SSH, dependency changes, or automatic retries.
set -euo pipefail
scope=${1:-compile-mlp}
mode=${2:-default}
dynamic=${3:-auto}
trace=${PROGEN_PROFILE_TRACE:-0}
abba=${PROGEN_BENCH_ABBA:-0}
case "$scope" in original|compile-gelu|compile-mlp|compile-attention|compile-block) ;; *) echo "Unknown scope: $scope" >&2; exit 2 ;; esac
case "$mode" in default|reduce-overhead) ;; *) echo "Unknown mode: $mode" >&2; exit 2 ;; esac
case "$dynamic" in auto|true|false) ;; *) echo "Unknown dynamic policy: $dynamic" >&2; exit 2 ;; esac
case "$trace:$abba" in 0:0|0:1|1:0|1:1) ;; *) echo 'PROGEN_PROFILE_TRACE and PROGEN_BENCH_ABBA must be 0 or 1' >&2; exit 2 ;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p data
run_root=$(mktemp -d "$root/data/torch-compile.${scope}.${mode}.${dynamic}.XXXXXX")
chmod 777 "$run_root"
echo "Run root: $run_root"
git rev-parse HEAD > "$run_root/commit.txt"
git status --short --branch > "$run_root/git-status.txt"
finish_run() {
  code=$?
  trap - EXIT
  status=failed
  if [[ $code -eq 0 ]]; then status=completed; fi
  if ! python tools/write_compile_manifest.py "$run_root" --status "$status" --include-cache-source; then
    echo 'Evidence manifest generation failed' >&2
    if [[ $code -eq 0 ]]; then code=1; fi
  fi
  if ! python -c 'import sys; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(sys.argv[1]))' "$run_root"; then
    echo 'Run output permissions could not be finalized' >&2
    if [[ $code -eq 0 ]]; then code=1; fi
  fi
  if [[ $code -ne 0 ]]; then status=failed; fi
  echo "Run $status: $run_root (exit=$code)"
  exit "$code"
}
trap finish_run EXIT
export PROGEN_COMPILE_SCOPE="$scope" PROGEN_COMPILE_MODE="$mode" PROGEN_COMPILE_DYNAMIC="$dynamic"
export TORCH_LOGS=graph_breaks,recompiles
export TORCHINDUCTOR_CACHE_DIR="$run_root/cache/inductor" TRITON_CACHE_DIR="$run_root/cache/triton"
printf 'scope=%s\nmode=%s\ndynamic=%s\nprofile_trace=%s\nbench_abba=%s\nprofile_module_scopes=false\nprofile_load_order=B1,B8\n' \
  "$scope" "$mode" "$dynamic" "$trace" "$abba" > "$run_root/configuration.txt"
stage() { python tools/run_compile_stage.py --run-root "$run_root" --stage "$1" -- "${@:2}"; }
if [[ "$scope" != original ]]; then
  stage primitive python -u tools/probe_torch_compile.py --device cuda:0 --mode "$mode" --dynamic "$dynamic" \
    --quiet --report "$run_root/primitive.json"
  stage scope python -u tools/probe_torch_compile.py --device cuda:0 --scope "$scope" --real-width --instances 27 \
    --mode "$mode" --dynamic "$dynamic" --quiet --report "$run_root/scope.json"
fi
PROGEN_COMPILE_REPORT="$run_root/diagnostic-backend.json" \
  stage diagnostic python -u tools/diagnose_torch_compile.py --device cuda:0 --repeat 2 \
    --report "$run_root/diagnostic.json"
benchmark() {
  label=$1
  submission=$2
  PROGEN_COMPILE_REPORT="$run_root/$label-backend.json" \
    stage "$label" python -u tools/benchmark_inference.py --submission "$submission" --warmup 3 --repeat 5 \
      --output-root "$run_root/bench/$label"
}
if [[ "$abba" == 1 ]]; then
  benchmark baseline-1 baseline
  benchmark "$scope-1" torch_compile
  benchmark "$scope-2" torch_compile
  benchmark baseline-2 baseline
else
  benchmark baseline baseline
  benchmark "$scope" torch_compile
fi
# Preserve B1 -> B8 input history within each Solution process. Use no module
# hooks for this compiler comparison; never interpret event sums as HBM bytes.
trace_args=()
if [[ "$trace" == 1 ]]; then trace_args=(--trace); fi
profile_scopes=(original)
if [[ "$scope" != original ]]; then profile_scopes+=("$scope"); fi
for profile_scope in "${profile_scopes[@]}"; do
  PROGEN_COMPILE_SCOPE="$profile_scope" PROGEN_COMPILE_REPORT="$run_root/profile-$profile_scope-backend.json" \
    stage "profile-$profile_scope" python -u tools/profile_inference.py --submission torch_compile \
      --load load1_b1_l32_g256 --load load2_b8_l32_g256 \
      --profile-tokens 8 --activities cpu+cuda --no-module-scopes "${trace_args[@]}" \
      --output-root "$run_root/profile/$profile_scope"
done
stage summary python tools/summarize_torch_compile.py "$run_root"
