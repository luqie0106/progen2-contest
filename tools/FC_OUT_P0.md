# fc_out P0 diagnostics

Diagnostic scripts live in `tools/`; generated logs live in the ignored
`data/fc-out-p0/`. They do not modify model/runtime code, select a GEMM solution,
run tuning, compile dependencies, profile, benchmark or run the full model.

`run_fc_out_p0.sh --inventory` reads DTK ELF exports, target declarations and
PyTorch introspection. `--verify` performs metadata-only f32 solution enumeration
and exactly one default M=8 FP32 Linear to obtain BLAS trace/bench logs.

The runner accepts diagnostics commits descending from runtime baseline
`40c8d8ce371e37bb5c37b641512bd47479d904ed` and verifies the relevant tracked
runtime files still match that baseline, including working-tree changes.
The branch need not retain the integration branch name or exact original HEAD.

For the next P0 step after `run.z7p1If`, on the DCU server:

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin codex/fc-out-p0-diagnostics
# Run the first switch only if this local branch does not yet exist:
git switch --track origin/codex/fc-out-p0-diagnostics
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse HEAD
ls -lh tools/run_fc_out_p0.sh tools/fc_out_p0_enumerate_types.py tools/fc_out_p0_default_dispatch.py
bash -n tools/run_fc_out_p0.sh
bash tools/run_fc_out_p0.sh --verify
```

If already on the diagnostic branch, omit the tracking switch. If the local
branch already exists but another branch is checked out, use
`git switch codex/fc-out-p0-diagnostics`. Do not reset, stash automatically or
force a switch/pull if Git reports a conflict. An unrelated untracked
`checkpoints` path is preserved.

The output path printed by the runner is the only directory to inspect. Check
`exit-codes.txt`, both JSON files and both stderr files. Return any generated
`rocblas-trace.log` and `rocblas-bench.log`; absent logs remain unknown evidence.
There is no performance interpretation of these outputs.

The enumeration probe verifies target header declarations, integer width and
explicit enum values before ctypes calls. A header mismatch stops the query;
it does not establish API absence. Type-level indices do not establish support
for the actual fc_out problem, and no enumerated index is executed.

TunableOp remains disabled for the default call and search is disabled for that
process. No precision flag is changed. PyTorch/ctypes scripts have not yet been
validated on the target by this commit; local checks cover syntax and static
safety boundaries only.
