# Server handoff (source bundle, no remote push)

The experiment commit has not been pushed. Pulling integration alone does not
retrieve this prototype. Upload the provided `persistent-decode.bundle` to
`/public/home/xdzs2026_b0651/results/persistent-decode.bundle` first. This bundle
contains only the experiment commits and requires the recorded integration base.
Run the following in the already activated DCU Python environment. Stop on any
failure; do not reset/stash or override an existing experiment worktree.

```bash
set -e
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin integration/fp32-optimized
# Update only if this checkout actually is the integration branch.
if [ "$(git branch --show-current)" = integration/fp32-optimized ]; then
  git pull --ff-only origin integration/fp32-optimized
fi
git cat-file -e 73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2^{commit}
git bundle verify /public/home/xdzs2026_b0651/results/persistent-decode.bundle
git fetch /public/home/xdzs2026_b0651/results/persistent-decode.bundle \
  refs/heads/exp/persistent-decode-kernel:refs/heads/exp/persistent-decode-kernel
git worktree add /public/home/xdzs2026_b0651/results/persistent-decode-source \
  exp/persistent-decode-kernel
cd /public/home/xdzs2026_b0651/results/persistent-decode-source
git status
git branch --show-current
git log -1 --format='%H %s'
ls -lh persistent_decode/{kernel,probe,launch,check}.py
# Link only untracked model assets; do not change model permissions.
python - <<'PY'
from pathlib import Path
source = Path('/root/progen2-contest/progen2/checkpoints/progen2-medium')
target = Path('progen2/checkpoints/progen2-medium')
assert source.is_dir()
for item in source.iterdir():
    dest = target / item.name
    if not dest.exists() and not dest.is_symlink():
        dest.symlink_to(item, target_is_directory=item.is_dir())
PY
test -f progen2/checkpoints/progen2-medium/config.json
# Use the existing helper without following the checkpoint link.
python -c "import sys; from pathlib import Path; sys.path.insert(0,'tools'); from run_storage import set_run_permissions; set_run_permissions(Path('persistent_decode')); Path('.').chmod(0o777)"
python persistent_decode/check_local.py
python persistent_decode/launch.py
```

The launcher prints the full `RESULT_DIRECTORY` and `EVIDENCE_TAR` paths, including
on child failure. For the exact printed result directory, run:

```bash
cd /public/home/xdzs2026_b0651/results/persistent-decode-source
git status
git branch --show-current
ls -lh persistent_decode/check.py
# Replace THIS_RUN with this run's printed directory name, never an older run.
python persistent_decode/check.py /public/home/xdzs2026_b0651/results/THIS_RUN
```

Return the printed .tar. LOCAL_PASS still needs full Token/Graph and complete
generation gates; it does not authorize a performance claim or integration merge.
