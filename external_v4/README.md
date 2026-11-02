# Supplied v4 reproduction

`solution.py` is an unchanged copy of the user's supplied
`solution_v4.py`, SHA256
`b9671cf65030d6833f477ebad0862fb6a5a27b82dc1503c7605af5831e884117`.
Its comments are claims to verify, not established numerical/performance proof.
No changes to baseline, submission, native dispatch, public cases or timer.

This branch starts at `exp/mlp-dispatch-integration@b00fb93`; the external code
is a standalone entry and does not inherit the integration's patched kernels.
The run script tests baseline, current MLP combination, then external_v4 in
three independent processes using the original public tester. Four full loads,
one warmup plus one measured request each. TunableOp/tuning are disabled for all
three processes, matching the current combination's fixed policy. QKV/joint-RoPE
flags apply to the current combination and are ignored by external_v4/baseline.
No profiler, retries, source modifications or automatic merges.

The external implementation retains its own Graph failure fallback unchanged.
The reviewer requires all four capture messages and no fallback message to label
Graph observed; fallback timings must not be called a Graph reproduction.
Messages are runtime observations, not a device trace or proof of numerical
equivalence. Public Token consistency is checked independently for every load.
Changing GEMM shape/softmax extent is not proof of bitwise equivalence.

Run on an idle DCU. Stop if status, switch or pull shows a conflict; preserve all
local edits. Existing untracked files are recorded, not removed. These scripts
do not import arbitrary untracked files deliberately, but the Python environment
and model package must still be reviewed when reproducing results.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/v4-graph-validation
git pull --ff-only origin exp/v4-graph-validation
git log -1 --oneline
ls -lh external_v4/solution.py tools/run_external_v4.sh tools/review_external_v4.py
sha256sum external_v4/solution.py

RUN_DIR="results/external-v4/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$(dirname "$RUN_DIR")"
set -o pipefail
bash tools/run_external_v4.sh "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
python tools/review_external_v4.py "$RUN_DIR" > "${RUN_DIR}.offline-review.json"
cat "${RUN_DIR}.offline-review.json"
tar -czf "${RUN_DIR}.tar.gz" "$RUN_DIR" "${RUN_DIR}.log" "${RUN_DIR}.offline-review.json"
```

A stopped run must be preserved, not overwritten or replaced with older JSON.
This is a reproduction screen, not
ABBA performance acceptance or a contest score. Hardware remains NOT_RUN until
the server command completes and the results are reviewed.
