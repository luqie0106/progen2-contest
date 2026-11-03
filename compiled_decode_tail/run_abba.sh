#!/usr/bin/env bash
set -euo pipefail
cd /root/progen2-contest
ROOT=/public/home/xdzs2026_b0651/results/compiled-decode-tail
SCREEN="$ROOT/20261103T011337Z-screen-9LaDBT"
mkdir -p "$ROOT"
chmod 777 /public/home/xdzs2026_b0651/results "$ROOT"
RUN=$(mktemp -d "$ROOT/$(date -u +%Y%m%dT%H%M%SZ)-abba-XXXXXX")
chmod 777 "$RUN"
export TAIL_RUN="$RUN"
finish() {
  code=$?
  echo "$code" > "$RUN/exit-code.txt"
  python -c 'import os; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(os.environ["TAIL_RUN"]))'
  tar -C "$ROOT" -cf "$RUN.tar" "$(basename "$RUN")"
  chmod 777 "$RUN.tar"
  echo "RESULT_TAR=$RUN.tar"
  exit "$code"
}
trap finish EXIT
python -u compiled_decode_tail/abba.py --screen "$SCREEN" --out "$RUN" > "$RUN/session.log" 2>&1
