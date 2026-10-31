#!/usr/bin/env bash
# Save the driver output and package this invocation, including failed runs.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/qkv-combination || exit 1
session=$(mktemp -d "$PWD/data/qkv-combination/session.XXXXXX") || exit 1
printf 'SESSION=%s\n' "$session"
printf '%q ' "${PYTHON:-python}" tools/run_qkv_combination.py --output-root "$session" > "$session/invocation.txt"
printf '\n' >> "$session/invocation.txt"
"${PYTHON:-python}" tools/run_qkv_combination.py --output-root "$session" > "$session/runner.stdout" 2> "$session/runner.stderr"
status=$?
printf '%s\n' "$status" > "$session/runner-exit-code.txt"
tar -czf "$session.tar.gz" -C "$(dirname "$session")" "$(basename "$session")" || exit 1
printf 'EXIT=%s\nARTIFACT=%s.tar.gz\n' "$status" "$session"
exit "$status"
