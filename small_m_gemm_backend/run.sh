#!/usr/bin/env bash
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
RESULT_ROOT=/public/home/xdzs2026_b0651/results/small-m-gemm-backend
mkdir -p "$RESULT_ROOT"
chmod 777 /public/home/xdzs2026_b0651/results "$RESULT_ROOT"
RUN=$(mktemp -d "$RESULT_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
chmod 777 "$RUN"
finish() {
  code=$?
  printf '%s\n' "$code" > "$RUN/exit-code.txt"
  python - "$ROOT" "$RUN" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'tools'))
from run_storage import set_run_permissions
set_run_permissions(Path(sys.argv[2]))
PY
  tar -cf "$RUN.tar" -C "$RESULT_ROOT" "$(basename "$RUN")"
  chmod 777 "$RUN.tar"
  printf '\nResult: %s\nArchive: %s.tar\n' "$RUN" "$RUN"
}
trap finish EXIT
export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
export TORCH_EXTENSIONS_DIR="$RUN/torch_extensions"
export TRITON_CACHE_DIR="$RUN/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$RUN/inductor_cache"
git status --short --branch > "$RUN/git-status.txt"
git rev-parse HEAD > "$RUN/commit.txt"
python -u small_m_gemm_backend/probe.py --out "$RUN" > "$RUN/run.log" 2>&1
exit $?
