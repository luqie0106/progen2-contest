#!/usr/bin/env bash
# Four-factor ablation, independent processes; forward/reverse order by default.
set -euo pipefail
backend=${1:-sdpa-auto}
rounds=${2:-2}
case "$backend" in sdpa-auto|sdpa-math|sdpa-flash) ;; *) echo 'Expected sdpa-auto, sdpa-math or sdpa-flash' >&2; exit 2 ;; esac
case "$rounds" in 1|2) ;; *) echo 'Rounds must be 1 or 2' >&2; exit 2 ;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p data
run_root=$(mktemp -d "$root/data/sdpa-compile.${backend}.XXXXXX")
echo "Run root: $run_root"
git rev-parse HEAD > "$run_root/commit.txt"
git status --short --branch > "$run_root/git-status.txt"
printf 'attention_backend=%s\nrounds=%s\ncompile_scope=compile-mlp\nmode=default\ndynamic=auto\nqkv_layout=native\nwarmup=3\nrepeat=5\n' "$backend" "$rounds" > "$run_root/configuration.txt"
finish() {
  code=$?
  trap - EXIT
  status=failed
  if [[ $code -eq 0 ]]; then status=completed; fi
  python tools/write_compile_manifest.py "$run_root" --status "$status" --include-cache-source || code=1
  python -c 'import sys; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(sys.argv[1]))' "$run_root" || code=1
  echo "Run finished: $run_root (exit=$code)"
  exit "$code"
}
trap finish EXIT
# Override inherited experiment settings for every group, including baseline.
export PROGEN_QKV_LAYOUT=native PROGEN_COMPILE_MODE=default PROGEN_COMPILE_DYNAMIC=auto
export TORCH_LOGS=graph_breaks,recompiles
for ((round=1; round<=rounds; round++)); do
  groups=(baseline sdpa compile combined)
  if [[ $round == 2 ]]; then groups=(combined compile sdpa baseline); fi
  for group in "${groups[@]}"; do
    label="round${round}-${group}"
    submission=sdpa_compile
    export PROGEN_ATTENTION_BACKEND=original PROGEN_COMPILE_SCOPE=original
    case "$group" in
      baseline) submission=baseline ;;
      sdpa) export PROGEN_ATTENTION_BACKEND="$backend" ;;
      compile) export PROGEN_COMPILE_SCOPE=compile-mlp ;;
      combined) export PROGEN_ATTENTION_BACKEND="$backend" PROGEN_COMPILE_SCOPE=compile-mlp ;;
    esac
    export PROGEN_COMPILE_REPORT="$run_root/$label-backend.json"
    # Separate cold compiler caches per group and round; never share compiled artifacts.
    export TORCHINDUCTOR_CACHE_DIR="$run_root/cache/$label/inductor"
    export TRITON_CACHE_DIR="$run_root/cache/$label/triton"
    python tools/run_compile_stage.py --run-root "$run_root" --stage "$label" -- \
      python -u tools/benchmark_inference.py --submission "$submission" --warmup 3 --repeat 5 \
      --output-root "$run_root/bench/$label"
  done
done
python tools/check_sdpa_compile_results.py "$run_root" | tee "$run_root/ablation-summary.txt"
