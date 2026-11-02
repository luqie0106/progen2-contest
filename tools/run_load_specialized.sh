#!/usr/bin/env bash
# Invoke from /root/progen2-contest after fetching the delivered experiment ref.
set -euo pipefail
EXPECTED_SHA=${1:?Usage: bash run_load_specialized.sh FULL_DELIVERED_SHA}
SOURCE=$(git rev-parse --show-toplevel)
test "$(git rev-parse origin/feat/load-specialized-execution)" = "$EXPECTED_SHA"
SESSION=$(mktemp -d /public/home/xdzs2026_b0651/results/load-specialized.XXXXXX)
CODE="$SESSION/code"
archive_session() {
    result=$?
    trap - EXIT
    printf '%s\n' "$result" > "$SESSION/exit-code.txt"
    # Code is already identified by Git SHA; include only logs/raw evidence.
    tar --exclude=code -czf "$SESSION.tar.gz" -C "$(dirname "$SESSION")" "$(basename "$SESSION")"
    printf 'EXIT_CODE=%s\nSESSION=%s\nARCHIVE=%s\n' "$result" "$SESSION" "$SESSION.tar.gz"
    exit "$result"
}
trap archive_session EXIT
git worktree add --detach "$CODE" "$EXPECTED_SHA" > "$SESSION/setup.log" 2>&1
# Reuse distributed assets without copying weights or touching the main checkout.
for asset in "$SOURCE"/progen2/checkpoints/progen2-medium/*; do
    target="$CODE/progen2/checkpoints/progen2-medium/${asset##*/}"
    if [[ ! -e "$target" ]]; then ln -s "$asset" "$target"; fi
done
cd "$CODE"
git status --short --branch >> "$SESSION/setup.log"
git rev-parse HEAD > "$SESSION/execution-sha.txt"
ls -lh load_specialized_execution/solution.py tools/run_load_specialized.py >> "$SESSION/setup.log"
python3 tools/check_load_specialized.py > "$SESSION/local-checks.log" 2>&1
python3 -u tools/run_load_specialized.py --expect-sha "$EXPECTED_SHA" --out "$SESSION/evidence" \
    2>&1 | tee "$SESSION/run.log"
python3 tools/check_load_specialized.py --evidence "$SESSION/evidence" \
    2>&1 | tee "$SESSION/offline-check.log"
