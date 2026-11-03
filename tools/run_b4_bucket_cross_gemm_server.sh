#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/public/home/xdzs2026_b0651/results
run=$(python3 -c 'from pathlib import Path; from tools.run_storage import create_run_dir; print(create_run_dir(Path("/public/home/xdzs2026_b0651/results"), Path.cwd()))')
finish() {
    code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$run/exit-code.txt"
    python3 -c 'import sys; from pathlib import Path; from tools.run_storage import set_run_permissions; set_run_permissions(Path(sys.argv[1]))' "$run"
    tar -cf "$run.tar" -C "$root" "$(basename "$run")"
    chmod 777 "$run.tar"
    printf 'RESULT_DIR=%s\nARCHIVE=%s\nEXIT_CODE=%s\n' "$run" "$run.tar" "$code"
    exit "$code"
}
trap finish EXIT
{ git rev-parse HEAD; git status --short --branch; git log -1 --format='%H %P'; } > "$run/git-identity.txt"
python3 -u tools/run_b4_bucket_cross_gemm.py --model-dir progen2/checkpoints/progen2-medium --tokenizer progen2/tokenizer.json --candidate routed --protocol quick --out "$run/quick" > "$run/quick.log" 2>&1
python3 -u tools/run_b4_bucket_cross_gemm.py --model-dir progen2/checkpoints/progen2-medium --tokenizer progen2/tokenizer.json --candidate routed --protocol formal --out "$run/formal" > "$run/formal.log" 2>&1
