#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
root=/public/home/xdzs2026_b0651/results/racer-tree-probe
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
git diff -- submission/solution.py fc_out_integration tools/racer_gate0.py tools/racer_gate0_logic.py tools/racer_tree_probe.py tools/racer_tree_probe_core.py > "$out/source.diff"
python tools/check_racer_gate0.py 2>&1 | tee "$out/gate0_logic.log"
python tools/check_racer_tree_probe.py 2>&1 | tee "$out/tree_logic.log"
python tools/racer_tree_probe.py --output "$out" 2>&1 | tee "$out/run.log"
python tools/racer_tree_probe.py --check "$out" 2>&1 | tee "$out/offline_check.log"
