#!/usr/bin/env bash
set -euo pipefail
cd /root/progen2-contest
ROOT=/public/home/xdzs2026_b0651/results/graph-dataflow-compiled-tail
mkdir -p "$ROOT"
chmod 777 /public/home/xdzs2026_b0651/results "$ROOT"
RUN=$(mktemp -d "$ROOT/$(date -u +%Y%m%dT%H%M%SZ)-formal-XXXXXX")
chmod 777 "$RUN"
export COMBINATION_RUN="$RUN"
finish() {
  code=$?
  echo "$code" > "$RUN/exit-code.txt"
  python -c 'import os; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(os.environ["COMBINATION_RUN"]))'
  tar -C "$ROOT" -cf "$RUN.tar" "$(basename "$RUN")"
  chmod 777 "$RUN.tar"
  echo "RESULT_TAR=$RUN.tar"
  exit "$code"
}
trap finish EXIT
python -u graph_dataflow_compiled_tail/formal.py --out "$RUN" \
  --reuse-tokens "$ROOT/20261103T015053Z-screen-LB298N" > "$RUN/session.log" 2>&1
