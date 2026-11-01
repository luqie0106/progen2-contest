#!/usr/bin/env bash
# Invoke from repository root. Each stage stops subsequent stages on failure.
set -euo pipefail
mkdir -p results/mlp-native-decode-only
RUN="$(mktemp -d results/mlp-native-decode-only/v2-XXXXXXXX)"
OUT="$RUN/evidence"
echo "Results: $RUN"
export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
RC=0
for STAGE in numerical tokens gate2 benchmark; do
    set +e
    python -u tools/mlp_decode_v2.py --stage "$STAGE" --out "$OUT" \
        --phase1-archive reports/mlp-native-decode-only/v2-evidence/session-3lOwJuRH.raw-results.tar.gz \
        > "$RUN/$STAGE.stdout" 2> "$RUN/$STAGE.stderr"
    RC=$?
    set -e
    echo "$STAGE exit=$RC"
    tail -n 25 "$RUN/$STAGE.stdout"
    tail -n 25 "$RUN/$STAGE.stderr"
    if [ "$RC" -ne 0 ]; then break; fi
done
python - "$RUN" <<'PY'
from pathlib import Path
import sys
import tarfile
root=Path(sys.argv[1])
with tarfile.open(str(root)+'.raw-results.tar.gz','x:gz') as tar:
    for file in sorted(root.rglob('*')):
        if file.is_file() and file.suffix in ('.json','.jsonl','.md','.log','.stdout','.stderr'):
            tar.add(file,arcname=str(Path(root.name)/file.relative_to(root)))
print('Raw results:', str(root)+'.raw-results.tar.gz')
print('Tensor/logit evidence remains on server:',root)
PY
exit "$RC"
