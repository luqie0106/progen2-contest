#!/usr/bin/env bash
set -euo pipefail
cd /root/progen2-contest
ROOT=/public/home/xdzs2026_b0651/results/compiled-decode-tail
mkdir -p "$ROOT"
chmod 777 /public/home/xdzs2026_b0651/results "$ROOT"
RUN=$(mktemp -d "$ROOT/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
chmod 777 "$RUN"
export TAIL_RUN="$RUN"
finish() {
  code=$?
  echo "$code" > "$RUN/exit-code.txt"
  TAIL_RUN="$RUN" python -c 'import os; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(os.environ["TAIL_RUN"]))'
  tar -C "$ROOT" -cf "$RUN.tar" "$(basename "$RUN")"
  chmod 777 "$RUN.tar"
  echo "RESULT_TAR=$RUN.tar"
  exit "$code"
}
trap finish EXIT
{
  git status --short --branch
  git rev-parse HEAD
  git diff -- compiled_decode_tail cross_module_gemm full_step_graph
  sha256sum compiled_decode_tail/probe.py cross_module_gemm/core.py cross_module_gemm/solution.py full_step_graph/solution.py
  python -c 'import torch, triton; print("torch", torch.__version__, "hip", torch.version.hip, "triton", triton.__version__)'
} > "$RUN/identity.txt" 2>&1
TORCH_LOGS=output_code python -u compiled_decode_tail/probe.py > "$RUN/probe.log" 2>&1
