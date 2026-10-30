#!/usr/bin/env bash
# Run from the repository root in the existing DCU Python environment.
set -euo pipefail
variant=${1:-custom-gelu}
case "$variant" in
  eager|custom-gelu|compile-gelu|compile-mlp) ;;
  *) echo 'Expected eager, custom-gelu, compile-gelu or compile-mlp' >&2; exit 2 ;;
esac
mkdir -p data
run=$(mktemp -d "$PWD/data/mlp-fp32.${variant}.XXXXXX")
echo "Results: $run"
git rev-parse HEAD > "$run/commit.txt"
git status --short --branch > "$run/git-status.txt"
printf '{"variant":"%s","dtype":"float32","mode":"default","dynamic":"auto","order":["A1","B1","B2","A2"],"cache_policy":"separate_per_process"}\n' "$variant" > "$run/configuration.json"
export PROGEN_MLP_VARIANT="$variant" PROGEN_MLP_DTYPE=float32
export PROGEN_COMPILE_MODE=default PROGEN_COMPILE_DYNAMIC=auto
if [[ "$variant" == custom-gelu ]]; then
  TRITON_CACHE_DIR="$run/kernel-check/cache/triton" \
    python tools/check_mlp_fusion.py --device cuda:0 2>&1 | tee "$run/kernel-check.log"
fi
export TORCHINDUCTOR_CACHE_DIR="$run/precision-cache/inductor"
export TRITON_CACHE_DIR="$run/precision-cache/triton"
export PROGEN_COMPILE_REPORT="$run/precision.backend.json"
python -u tools/diagnose_precision.py --submission mlp_fusion --device cuda:0 \
  --output-root "$run/precision" 2>&1 | tee "$run/precision.log"
python tools/summarize_mlp_fp32.py "$run" --precision-only
for group in A1 B1 B2 A2; do
  submission=baseline
  if [[ "$group" == B* ]]; then submission=mlp_fusion; fi
  export TORCHINDUCTOR_CACHE_DIR="$run/$group/cache/inductor"
  export TRITON_CACHE_DIR="$run/$group/cache/triton"
  export PROGEN_COMPILE_REPORT="$run/$group.backend.json"
  python -u tools/benchmark_inference.py --submission "$submission" --device cuda:0 \
    --warmup 3 --repeat 5 --output-root "$run/$group/results" \
    2>&1 | tee "$run/$group.log"
done
# Results are one directory below each group for unambiguous offline lookup.
python tools/summarize_mlp_fp32.py "$run"
