#!/usr/bin/env bash
# Usage: bash .../run_two_abba.sh EXPECTED_FULL_HEAD ABSOLUTE_PERSISTENT_PARENT
# Run from the reviewed checkout, in a confirmed exclusive DCU window.
set -euo pipefail
EXPECTED_HEAD=${1:?Supply the exact reviewed execution commit}
PARENT=${2:?Supply an absolute persistent NFS directory}
[[ $EXPECTED_HEAD =~ ^[0-9a-f]{40}$ && $PARENT = /* ]]
[[ $(git branch --show-current) = feat/graph-ablation-revival ]]
[[ $(git rev-parse HEAD) = "$EXPECTED_HEAD" ]]
mkdir -p "$PARENT"
SESSION=$(mktemp -d "$PARENT/abba-two-XXXXXXXX")
echo "EXACT_SESSION=$SESSION"
# Preserve partial logs and results on every failure; never delete or retry.
printf 'EXACT_SESSION=%s\nEXPECTED_HEAD=%s\n' "$SESSION" "$EXPECTED_HEAD" > "$SESSION/execution-summary.txt"
git status --porcelain > "$SESSION/git-status.txt"
git rev-parse HEAD > "$SESSION/head.txt"
git show -s --format='%H %P%n%s' > "$SESSION/commit.txt"
git diff --binary > "$SESSION/tracked.patch"
python - "$SESSION" <<'PY'
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,'tools')
from graph_ablation_common import identity,CONFIG
from run_graph_ablation import preflight
out=Path(sys.argv[1]);before=identity()
(out/'identity.json').write_text(json.dumps(before,indent=2)+'\n')
(out/'policy.json').write_text(json.dumps(CONFIG,indent=2)+'\n')
preflight(before)
assets={
'progen2/checkpoints/progen2-medium/pytorch_model.bin':'545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2',
'progen2/checkpoints/progen2-medium/config.json':'47b1053ce3bcf31e58566330b07c6cae8c75a9e532cae68a695d7126cc61d9c8',
'progen2/tokenizer.json':'e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc'}
from mlp_native_common import sha
actual={p:sha(p) for p in assets}
(out/'asset-sha256.json').write_text(json.dumps(actual,indent=2)+'\n')
if actual!=assets:raise ValueError('Public asset hash mismatch')
import public_test
public_test.configure_runtime()
import torch
from mlp_native_environment import environment,require_runtime
e=environment(torch)
(out/'environment.json').write_text(json.dumps(e,indent=2)+'\n')
require_runtime(torch,e)
if (str(torch.__version__).split('+')[0]!='2.4.1' or
    str(torch.version.hip)!='6.1.25065' or not str(e['arch']).startswith('gfx936')):
    raise ValueError('Runtime differs from audited Torch/HIP/DCU environment')
PY
python tools/check_graph_ablation.py > "$SESSION/local-contract-check.log" 2>&1
cat "$SESSION/local-contract-check.log"
for VARIANT in revive_double_add no_joint; do
    [[ $(git rev-parse HEAD) = "$EXPECTED_HEAD" ]]
    RUN="$SESSION/$VARIANT"
    ARCHIVE="$PARENT/$(basename "$SESSION")-$VARIANT.tar.gz"
    set +e
    python -u tools/run_graph_ablation.py --phase abba --variant "$VARIANT" --out "$RUN" 2>&1 | tee "${RUN}.log"
    PIPE_RC=("${PIPESTATUS[@]}")
    RUN_RC=${PIPE_RC[0]}
    TEE_RC=${PIPE_RC[1]}
    python tools/review_graph_ablation.py "$RUN" > "${RUN}.offline-review.json" 2> "${RUN}.offline-review.stderr"
    REVIEW_RC=$?
    # A STOPPED candidate can be described by review() with exit 0; reject it here.
    python - "$RUN" "$VARIANT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]);variant=sys.argv[2]
r=json.loads(Path(str(out)+'.offline-review.json').read_text())
if r['phase']!='abba' or r['variants'][variant]['status']!='COMPLETED':
    raise ValueError('Not a complete ABBA')
rows=r['variants'][variant]['loads']
if set(rows)!={'load1_b1_l32_g256','load2_b8_l32_g256'}:
    raise ValueError('Required loads missing')
PY
    COMPLETE_RC=$?
    set -e
    printf 'RUN_RC=%s TEE_RC=%s REVIEW_RC=%s COMPLETE_RC=%s\n' "$RUN_RC" "$TEE_RC" "$REVIEW_RC" "$COMPLETE_RC" | tee "${RUN}.exit-codes.txt"
    # Include entire session so preflight, raw files and earlier candidate survive.
    # noclobber protects archives and manifests even if an unexpected name exists.
    set +e
    (set -C; tar -czf - -C "$PARENT" "$(basename "$SESSION")" > "$ARCHIVE")
    TAR_RC=$?
    printf 'TAR_RC=%s\n' "$TAR_RC" > "${RUN}.archive-status.txt"
    HASH_RC=1
    if (( TAR_RC == 0 )); then
        (set -C; sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256")
        HASH_RC=$?
    fi
    set -e
    printf 'TAR_RC=%s HASH_RC=%s\n' "$TAR_RC" "$HASH_RC"
    if (( RUN_RC != 0 || TEE_RC != 0 || REVIEW_RC != 0 || COMPLETE_RC != 0 || TAR_RC != 0 || HASH_RC != 0 )); then
        echo "STOP: preserve EXACT_SESSION and any partial archive; do not run another candidate"
        exit 1
    fi
done
echo "Both candidate sessions archived; hardware results require independent review. EXACT_SESSION=$SESSION"
