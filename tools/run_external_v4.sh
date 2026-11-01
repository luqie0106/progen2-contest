#!/usr/bin/env bash
# One public-test run per entry; no timing modifications, retries or profiling.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -ne 1 ]]; then
  echo "Usage: bash tools/run_external_v4.sh results/external-v4/<new-session>" >&2
  exit 2
fi
if [[ "$(git branch --show-current)" != exp/v4-graph-validation ]]; then
  echo 'Expected exp/v4-graph-validation; checkout preserved.' >&2
  exit 1
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo 'Tracked changes present; preserve them and review before testing.' >&2
  exit 1
fi
RUN_DIR="$1"
if [[ -e "$RUN_DIR" ]]; then
  echo 'Session already exists; do not overwrite or retry.' >&2
  exit 1
fi
mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short --branch > "$RUN_DIR/git-status.txt"
sha256sum external_v4/solution.py baseline/solution.py mlp_block_dispatch/solution.py \
  public_test.py public_test_data/public_cases.json \
  progen2/models/progen/modeling_progen.py > "$RUN_DIR/sources.sha256"
python - <<'PY'
import hashlib
from pathlib import Path
p=Path('external_v4/solution.py')
if hashlib.sha256(p.read_bytes()).hexdigest()!='b9671cf65030d6833f477ebad0862fb6a5a27b82dc1503c7605af5831e884117':
    raise SystemExit('External v4 differs from supplied original')
PY
export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
export PROGEN_QK_JOINT_ROPE=1 PROGEN_QKV_GROUPED=1
export PYTHONHASHSEED=20261101
python - <<'PY' > "$RUN_DIR/environment.json"
import json,os,platform,sys
keys=('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING','PROGEN_QK_JOINT_ROPE',
      'PROGEN_QKV_GROUPED','PYTHONHASHSEED','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES',
      'ROCR_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','MLP_NATIVE_DTK_ROOT')
print(json.dumps(dict(python=sys.version,platform=platform.platform(),
                     environment={k:os.environ.get(k) for k in keys}),indent=2))
PY
for ENTRY in baseline mlp_block_dispatch external_v4; do
  echo "START $ENTRY"
  DEVICE=cuda:0 RESULT_FILE="$RUN_DIR/$ENTRY.json" \
    bash run_public_test.sh "$ENTRY" 2>&1 | tee "$RUN_DIR/$ENTRY.log"
  echo "FINISH $ENTRY"
done
sha256sum --check "$RUN_DIR/sources.sha256" > "$RUN_DIR/source-check.txt"
[[ "$(git rev-parse HEAD)" == "$(cat "$RUN_DIR/commit.txt")" ]]
git status --short --branch > "$RUN_DIR/git-status-after.txt"
cmp "$RUN_DIR/git-status.txt" "$RUN_DIR/git-status-after.txt"
python tools/review_external_v4.py "$RUN_DIR" | tee "$RUN_DIR/review.json"
echo "EXACT_RUN=$RUN_DIR"
