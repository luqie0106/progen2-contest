#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-/public/home/xdzs2026_b0651/results/jgi-review-$(date +%Y%m%dT%H%M%S)}"
mkdir -p "$out"
# Keep generated wrappers and autotune choices for review of casts/copies/fallback.
export TORCH_COMPILE_DEBUG=1
export TORCH_COMPILE_DEBUG_DIR="$out/debug"
export TORCHINDUCTOR_CACHE_DIR="$out/inductor-cache"
export TORCH_LOGS="+inductor,output_code"
git rev-parse HEAD > "$out/commit.txt"
python tools/bench_joined_gemm_inductor.py --out "$out" 2>&1 | tee "$out/run.log"
