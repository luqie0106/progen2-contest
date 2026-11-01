#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
CAPTURE=${1:-/root/attention-out-proj-results/capture.IUOXOjWi/20261101T092001.973644Z}
INVENTORY=${2:-/root/attention-out-proj-results/shape-inventory-20261101T100012Z/result/inventory.json}
test -f "$CAPTURE/timing/sample_inventory.json"
test -f "$INVENTORY"
command -v timeout >/dev/null
OUT="/root/attention-out-proj-results/numerical-gate-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$OUT"
mkdir -p "$OUT"
set +e
timeout --signal=TERM --kill-after=10s 240s \
  python attention_out_proj_fp32/numerical_gate.py \
    --capture-run "$CAPTURE" --inventory "$INVENTORY" --output "$OUT/result" \
    > "$OUT/driver.log" 2>&1
RC=$?
set -e
printf '%s\n' "$RC" > "$OUT/exitcode"
ARCHIVE="/root/progen2-contest/$(basename "$OUT").tar.gz"
test ! -e "$ARCHIVE"
tar -czf "$ARCHIVE" -C "$(dirname "$OUT")" "$(basename "$OUT")"
sha256sum "$ARCHIVE"
printf 'Exit code: %s\nPlease return: %s\n' "$RC" "$ARCHIVE"
exit "$RC"
