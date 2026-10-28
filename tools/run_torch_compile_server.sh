#!/usr/bin/env bash
# Run manually on the server, from the selected commit. No SSH or package changes.
set -euo pipefail
scope=${1:-compile-mlp}
mode=${2:-default}
dynamic=${3:-auto}
case "$scope" in original|compile-gelu|compile-mlp|compile-attention|compile-block) ;; *) echo "Unknown scope: $scope" >&2; exit 2 ;; esac
case "$mode" in default|reduce-overhead) ;; *) echo "Unknown mode: $mode" >&2; exit 2 ;; esac
case "$dynamic" in auto|true|false) ;; *) echo "Unknown dynamic policy: $dynamic" >&2; exit 2 ;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p data
run_root=$(mktemp -d "$root/data/torch-compile.${scope}.${mode}.${dynamic}.XXXXXX")
echo "Run root: $run_root"
git rev-parse HEAD > "$run_root/commit.txt"
git status --short --branch > "$run_root/git-status.txt"
export PROGEN_COMPILE_SCOPE="$scope" PROGEN_COMPILE_MODE="$mode" PROGEN_COMPILE_DYNAMIC="$dynamic"
export TORCH_LOGS=graph_breaks,recompiles
# Fresh per-invocation disk caches, reused by this invocation's processes.
export TORCHINDUCTOR_CACHE_DIR="$run_root/cache/inductor" TRITON_CACHE_DIR="$run_root/cache/triton"
printf 'scope=%s\nmode=%s\ndynamic=%s\n' "$scope" "$mode" "$dynamic" > "$run_root/configuration.txt"
if [[ "$scope" != original ]]; then
  python -u tools/probe_torch_compile.py --device cuda:0 --mode "$mode" --dynamic "$dynamic" \
    --report "$run_root/primitive.json" 2>&1 | tee "$run_root/primitive.log"
  python -u tools/probe_torch_compile.py --device cuda:0 --scope "$scope" --real-width --instances 27 \
    --mode "$mode" --dynamic "$dynamic" --report "$run_root/scope.json" 2>&1 | tee "$run_root/scope.log"
fi
# Distinguish first full generation, backend compilation, and reuse calls.
PROGEN_COMPILE_REPORT="$run_root/diagnostic-backend.json" \
  python -u tools/diagnose_torch_compile.py --device cuda:0 --repeat 2 \
    --report "$run_root/diagnostic.json" 2>&1 | tee "$run_root/diagnostic.log"
# Existing timing and exact reference-comparison logic, all four loads.
python -u tools/benchmark_inference.py --submission baseline --warmup 3 --repeat 5 \
  --output-root "$run_root/bench/baseline" 2>&1 | tee "$run_root/baseline.log"
PROGEN_COMPILE_REPORT="$run_root/benchmark-backend.json" \
  python -u tools/benchmark_inference.py --submission torch_compile --warmup 3 --repeat 5 \
    --output-root "$run_root/bench/$scope" 2>&1 | tee "$run_root/benchmark.log"
# Compile and module hooks may interact: profile in a separate process and do
# not use hooks/module reports to establish compiler speed or module ownership.
PROGEN_COMPILE_REPORT="$run_root/profile-backend.json" \
  python -u tools/profile_inference.py --submission torch_compile --load load1_b1_l32_g256 \
    --profile-tokens 8 --activities cpu+cuda --output-root "$run_root/profile" \
    2>&1 | tee "$run_root/profile.log"
python tools/summarize_torch_compile.py "$run_root" | tee "$run_root/summary.txt"
echo "Completed: $run_root"
