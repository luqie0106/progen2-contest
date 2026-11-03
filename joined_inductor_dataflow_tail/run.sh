#!/usr/bin/env bash
set -euo pipefail
cd /root/progen2-contest
RESULT_ROOT=/public/home/xdzs2026_b0651/results/joined-inductor-dataflow-tail
mkdir -p "$RESULT_ROOT"
chmod 777 /public/home/xdzs2026_b0651/results "$RESULT_ROOT"
RUN=$(mktemp -d "$RESULT_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-formal-XXXXXX")
chmod 777 "$RUN"
export COMBINATION_RUN="$RUN"
finish() {
  code=$?
  trap - EXIT
  echo "$code" > "$RUN/exit-code.txt"
  python -c 'import os; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(os.environ["COMBINATION_RUN"]))'
  tar -C "$RESULT_ROOT" -cf "$RUN.tar" "$(basename "$RUN")"
  chmod 777 "$RUN.tar"
  echo "RESULT_DIR=$RUN"
  echo "RESULT_TAR=$RUN.tar"
  exit "$code"
}
trap finish EXIT
python -u joined_inductor_dataflow_tail/run.py --out "$RUN" > "$RUN/session.log" 2>&1
