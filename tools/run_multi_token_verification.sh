#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
root=${MULTI_TOKEN_RESULTS_ROOT:-/public/home/xdzs2026_b0651/results/multi-token-verification}
out=$(python - "$root" <<'PY'
from pathlib import Path
import sys
from tools.run_storage import create_run_dir
print(create_run_dir(Path(sys.argv[1]), Path.cwd()))
PY
)
finish() {
    code=$?
    trap - EXIT
    python - "$out" "$code" <<'PY'
from pathlib import Path
import sys
import tarfile
from tools.run_storage import set_run_permissions
run = Path(sys.argv[1])
(run / 'exit_code.txt').write_text(sys.argv[2] + '\n')
set_run_permissions(run)
archive = run.with_name(run.name + '.tar')
with tarfile.open(archive, 'w') as bundle:
    bundle.add(run, arcname=run.name,
               filter=lambda entry: None if entry.name.startswith(run.name + '/cache') else entry)
archive.chmod(0o777)
print('EVIDENCE_TAR=' + str(archive), flush=True)
PY
    exit "$code"
}
trap finish EXIT
echo "RUN_DIR=$out"
git status --short --branch > "$out/git_status.txt"
git rev-parse HEAD > "$out/commit.txt"
git diff -- multi_token_verification mlp_native/native.cpp tools/run_multi_token_verification.py tools/jacobi_matched_control.py tools/multi_token_parallel.py tools/multi_token_oracle.py tools/multi_token_probe.py tools/multi_token_draft.py tools/multi_token_compute.py tools/multi_token_real.py tools/multi_token_b2.py tools/multi_token_backoff.py > "$out/source.diff"
python tools/run_multi_token_verification.py --output "$out" "$@" 2>&1 | tee "$out/run.log"
python tools/run_multi_token_verification.py --check "$out" 2>&1 | tee "$out/offline_check.log"
