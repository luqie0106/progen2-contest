#!/usr/bin/env bash
# Run from an independent checkout under personal results; never alter integration.
set -uo pipefail
umask 000
ROOT=$(git rev-parse --show-toplevel) || exit 1
OUT=/public/home/xdzs2026_b0651/results/early-exit-draft
mkdir -p "$OUT"
chmod 777 "$OUT"
RUN=$(mktemp -d "$OUT/session-XXXXXX")
chmod 777 "$RUN"
finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > "$RUN/exit-code.txt"
  python - "$RUN" "$ROOT" <<'PY'
import sys, tarfile
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from tools.run_storage import set_run_permissions
run=Path(sys.argv[1])
set_run_permissions(run)
archive=run.with_suffix('.tar')
with tarfile.open(archive,'w') as tar:
    tar.add(run,arcname=run.name,filter=lambda info: None if '.cache' in Path(info.name).parts else info)
archive.chmod(0o777)
print('EVIDENCE_TAR='+str(archive),flush=True)
PY
  exit "$rc"
}
trap finish EXIT
git -C "$ROOT" status --short --branch > "$RUN/git-status.txt"
git -C "$ROOT" rev-parse HEAD > "$RUN/execution-sha.txt"
python -B "$ROOT/tools/early_exit_screen.py" --output-root "$RUN" "$@" 2>&1 | tee "$RUN/run.log"
rc=${PIPESTATUS[0]}
exit "$rc"
