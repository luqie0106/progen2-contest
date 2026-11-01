#!/usr/bin/env bash
# Run from the independent feature worktree under the original HIP Python env.
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
CAPTURE=${1:-/root/attention-out-proj-results/capture.IUOXOjWi/20261101T092001.973644Z}
test -f "$CAPTURE/timing/sample_inventory.json"
command -v timeout >/dev/null
OUT="/root/attention-out-proj-results/shape-inventory-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$OUT"
mkdir -p "$OUT"
set +e
timeout --signal=TERM --kill-after=10s 240s \
  python attention_out_proj_fp32/enumerate_solutions.py \
    --capture-run "$CAPTURE" --output "$OUT/result" \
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
