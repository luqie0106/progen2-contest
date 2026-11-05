#!/usr/bin/env bash
# Preserve one complete official run and package its evidence on success/failure.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO=$(pwd)
RUN=$(python - <<'PY'
from pathlib import Path
from tools.run_storage import create_run_dir
print(create_run_dir(Path('/public/home/xdzs2026_b0651/results'), Path.cwd()))
PY
)
export RUN
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$RUN/exit-code.txt"
  python - "$RUN" <<'PY'
from pathlib import Path
import sys
import tarfile
from tools.run_storage import set_run_permissions
run = Path(sys.argv[1])
set_run_permissions(run)
archive = run.with_suffix('.tar')
with tarfile.open(archive, 'w') as bundle:
    bundle.add(run, arcname=run.name, recursive=True)
archive.chmod(0o777)
print('EVIDENCE_TAR', archive, flush=True)
PY
  exit "$code"
}
trap finish EXIT
echo "RESULT_DIR $RUN"
git rev-parse HEAD > "$RUN/commit.txt"
git status --short > "$RUN/worktree-status.txt"
python - "$RUN" <<'PY'
import hashlib
from pathlib import Path
import sys
run = Path(sys.argv[1])
with (run / 'source-sha256.txt').open('w') as output:
    for path in sorted(Path('submission').rglob('*')):
        if path.is_file() and path.suffix in ('.py', '.cpp', '.hip', '.sh', '.txt') and not any(
                part in ('.cache', '__pycache__', 'evidence') for part in path.parts):
            output.write(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + str(path) + '\n')
PY
RESULT_FILE="$RUN/submission_public.json" bash run_public_test.sh "$REPO/submission" 2>&1 | tee "$RUN/submission.log"
python - "$RUN" <<'PY' | tee "$RUN/offline-check.txt"
import json
from pathlib import Path
import sys
run = Path(sys.argv[1])
result = json.loads((run / 'submission_public.json').read_text())
loads = result['loads']
expected = {'load1_b1_l32_g256': 256, 'load2_b8_l32_g256': 2048,
            'load3_b4_l32_g512': 2048, 'load4_b4_l512_g64': 256}
if (len(loads) != 4 or {row['load_id'] for row in loads} != set(expected)
        or not result['all_public_references_exact'] or any(
            row['same'] != row['total'] or row['total'] != expected[row['load_id']]
            or row['consistency_rate'] != 1.0 or not row['exact_match'] for row in loads)):
    raise SystemExit('SUBMISSION_RELEASE_CHECK_FAILED: require four exact loads')
log = (run / 'submission.log').read_text()
if 'BUILD_OK' not in log or 'PREFILL_GRAPH_CAPTURED' not in log:
    raise SystemExit('SUBMISSION_RELEASE_CHECK_FAILED: missing build/prefill capture record')
for row in loads:
    print(row['load_id'], row['time_s'], row['same'], '/', row['total'])
print('SUM_SECONDS', sum(row['time_s'] for row in loads))
print('SUBMISSION_RELEASE_CHECK_PASS')
PY
mkdir -p submission/evidence
cp "$RUN/submission.log" "$RUN/submission_public.json" submission/evidence/
chmod 777 submission/evidence submission/evidence/submission.log submission/evidence/submission_public.json
sha256sum submission/evidence/submission.log submission/evidence/submission_public.json | tee "$RUN/evidence-sha256.txt"
