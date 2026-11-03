#!/usr/bin/env bash
set -u
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
root=/public/home/xdzs2026_b0651/results/current-fp32-bottlenecks
mkdir -p "$root" || exit 1
chmod 777 "$root"
run=$(mktemp -d "$root/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX") || exit 1
chmod 777 "$run"
finish() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$run/exit_code.txt"
  python - "$run" <<'PY'
import sys
from pathlib import Path
from tools.run_storage import set_run_permissions
set_run_permissions(Path(sys.argv[1]))
PY
  tar -cf "$run.tar" -C "$root" "$(basename "$run")" && chmod 777 "$run.tar"
  printf 'EXIT_CODE %s\nRESULT_DIRECTORY %s\nEVIDENCE_TAR %s.tar\n' "$status" "$run" "$run"
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
export PROGEN_QK_JOINT_ROPE=1 PROGEN_QKV_GROUPED=1 PYTHONHASHSEED=20261101
python -u tools/current_fp32_bottlenecks.py --out "$run/measurement" "$@" 2>&1 | tee "$run/collection.log"
code=$?
if [ "$code" -ne 0 ]; then exit "$code"; fi
python -u tools/review_current_fp32_bottlenecks.py "$run/measurement" 2>&1 | tee "$run/review.log"
code=$?
exit "$code"
