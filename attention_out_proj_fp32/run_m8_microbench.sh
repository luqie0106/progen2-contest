#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
test "$(git branch --show-current)" = feat/attention-out-proj-fp32
test -z "$(git status --porcelain)"
CAPTURE=${1:-/root/attention-out-proj-results/capture.IUOXOjWi/20261101T092001.973644Z}
NUMERICAL=${2:-/root/attention-out-proj-results/numerical-gate-20261101T100923Z/result}
ROUTING=${3:-direct}
case "$ROUTING" in direct) LABEL=m8-micro ;; module) LABEL=m8-routing ;; *) exit 2 ;; esac
test -f "$CAPTURE/timing/sample_inventory.json"
test -f "$NUMERICAL/native_numerical.so"
OUT="/root/attention-out-proj-results/$LABEL-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$OUT"
mkdir -p "$OUT"
RC=0
for MODE in timing trace; do
  set +e
  timeout --signal=TERM --kill-after=10s 180s \
    python attention_out_proj_fp32/m8_microbench.py \
      --capture-run "$CAPTURE" --numerical-result "$NUMERICAL" \
      --mode "$MODE" --routing "$ROUTING" --output "$OUT/$MODE" > "$OUT/$MODE.log" 2>&1
  RC=$?
  set -e
  printf '%s\n' "$RC" > "$OUT/$MODE.exitcode"
  if [ "$RC" -ne 0 ]; then break; fi
done
ARCHIVE="/root/progen2-contest/$(basename "$OUT").tar.gz"
test ! -e "$ARCHIVE"
tar -czf "$ARCHIVE" -C "$(dirname "$OUT")" "$(basename "$OUT")"
sha256sum "$ARCHIVE"
printf 'Exit code: %s\nPlease return: %s\n' "$RC" "$ARCHIVE"
exit "$RC"
