#!/usr/bin/env bash
# Run from the shared server checkout; never switch its branch or modify its files.
set -euo pipefail
CHECKOUT=$(git rev-parse --show-toplevel)
RESULTS=/public/home/xdzs2026_b0651/results
mkdir -p "$RESULTS"
chmod 777 "$RESULTS"
CAMPAIGN=$(mktemp -d "$RESULTS/graph-decode-attention.XXXXXX")
chmod 777 "$CAMPAIGN"
WORKTREE="$CAMPAIGN/worktree"
mkdir -p "$CAMPAIGN/tmp"
chmod 777 "$CAMPAIGN/tmp"
export TMPDIR="$CAMPAIGN/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PROGEN_ATTENTION_CAMPAIGN="$CAMPAIGN"
printf 'CAMPAIGN=%s\n' "$CAMPAIGN"
finish() {
    local code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$CAMPAIGN/bootstrap-exit.txt"
    python - "$CAMPAIGN" "$CHECKOUT/tools" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[2])
from run_storage import set_run_permissions
run=Path(sys.argv[1]);set_run_permissions(run)
PY
    # Omit the worktree (including weight symlinks) and duplicate inner tar files.
    tar --exclude='./worktree' --exclude='*.tar' -cf "$CAMPAIGN.tar" -C "$CAMPAIGN" .
    chmod 777 "$CAMPAIGN.tar"
    printf 'BOOTSTRAP_EXIT=%s\nDOWNLOAD_ARCHIVE=%s.tar\n' "$code" "$CAMPAIGN"
    exit "$code"
}
trap finish EXIT
{
    git status --short --branch
    git branch --show-current
    git rev-parse origin/feat/graph-decode-attention
    # Existing local branch/worktree is deliberately not overwritten or switched.
    git worktree add --track -b feat/graph-decode-attention "$WORKTREE" origin/feat/graph-decode-attention
    cd "$WORKTREE"
    git status --short --branch
    git log -1 --format='%H %s'
    ls -lh graph_decode_attention/kernel.cu graph_decode_attention/solution.py tools/decode_attention_operator.py tools/run_decode_attention.py
    # Only readonly model assets are shared. Never chmod/follow the weight symlinks.
    shopt -s nullglob
    for weight in "$CHECKOUT"/progen2/checkpoints/progen2-medium/*.bin \
                  "$CHECKOUT"/progen2/checkpoints/progen2-medium/*.safetensors \
                  "$CHECKOUT"/progen2/checkpoints/progen2-medium/*.index.json; do
        target="progen2/checkpoints/progen2-medium/$(basename "$weight")"
        if [[ ! -e "$target" ]]; then ln -s "$weight" "$target"; fi
    done
    python tools/check_decode_attention.py
} >> "$CAMPAIGN/bootstrap.log" 2>&1
cd "$WORKTREE"
# All gates advance automatically; failure preserves this exact session, with no retries.
set +e
python -u tools/run_decode_attention.py --output-root "$CAMPAIGN/runs" "$@" 2>&1 | tee "$CAMPAIGN/run.log"
RUN_CODES=("${PIPESTATUS[@]}")
set -e
# Extract only the exact run path printed by this invocation, never a directory glob/latest lookup.
SESSION=$(sed -n 's/^EXACT_RUN=//p' "$CAMPAIGN/run.log")
if [[ -z "$SESSION" || "$SESSION" == *$'\n'* ]]; then
    printf 'Expected one exact session path\n' >&2
    exit 1
fi
if python tools/review_decode_attention.py "$SESSION" 2>&1 | tee "$CAMPAIGN/offline-review.log"; then
    REVIEW_CODE=0
else
    REVIEW_CODE=$?
fi
printf 'RUN_EXIT=%s\nLOG_EXIT=%s\nREVIEW_EXIT=%s\n' "${RUN_CODES[0]}" "${RUN_CODES[1]}" "$REVIEW_CODE" > "$CAMPAIGN/stage-exits.txt"
if (( RUN_CODES[0] != 0 )); then exit "${RUN_CODES[0]}"; fi
if (( RUN_CODES[1] != 0 )); then exit "${RUN_CODES[1]}"; fi
exit "$REVIEW_CODE"
