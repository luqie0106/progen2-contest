#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
test "$(git branch --show-current)" = feat/attention-output-projection
test -z "$(git status --porcelain)"
CAPTURE=${1:?Specify the exact reviewed capture run directory}
test -f "$CAPTURE/timing/sample_inventory.json"
command -v timeout >/dev/null
OUT="/root/attention-out-proj-results/decode-gemv-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$OUT"
mkdir -p "$OUT"
set +e
timeout --signal=TERM --kill-after=10s 300s \
  python attention_output_projection/run.py --capture-run "$CAPTURE" --output "$OUT/result" \
  > "$OUT/driver.log" 2>&1
RC=$?
set -e
printf '%s\n' "$RC" > "$OUT/exitcode"
ARCHIVE="$OUT.tar.gz"
test ! -e "$ARCHIVE"
tar -czf "$ARCHIVE" -C "$(dirname "$OUT")" "$(basename "$OUT")"
sha256sum "$ARCHIVE"
printf 'Exit code: %s\nReturn: %s\n' "$RC" "$ARCHIVE"
exit "$RC"
