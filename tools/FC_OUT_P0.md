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

## Continue after the `verify.OqHeTr` typedef guard failure

The target header uses `#if defined(rocblas_ILP64)` for int64 and an `#else`
default of int32. The enumeration probe now recognizes that exact conditional
and binds its default LP64 declaration. It still rejects an explicit ILP64
definition, unknown typedef forms or conflicting declarations.

The reported `tunableop_results0.csv` is empty, so it supplies no reusable
solution. The default GEMM source was already confirmed; rerun enumeration only,
not `--verify`:

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse HEAD
ls -lh tools/fc_out_p0_enumerate_types.py
task_p0_run=$(mktemp -d data/fc-out-p0/enumerate.XXXXXX)
task_enum_rc=0
python -B tools/fc_out_p0_enumerate_types.py > "$task_p0_run/type-solutions.json" 2> "$task_p0_run/type-solutions.stderr" || task_enum_rc=$?
printf 'enumeration_exit=%s\n' "$task_enum_rc" > "$task_p0_run/exit-codes.txt"
printf 'P0 output: %s\n' "$task_p0_run"
cat "$task_p0_run/exit-codes.txt"
```

Return that exact directory. No GEMM/algorithm is executed by this query; any
indices remain type-level candidates until actual problem support is checked.

## Continue after successful type enumeration (`enumerate.TGhpRH`)

The target reported 589 f32 type-level candidates. To query only the captured
M=8 problem, use the exact prior default-call directory, not a guessed parameter
set or the latest directory. This mode reads the prior trace/bench/dispatch JSON,
checks their agreement, and validates the target problem-query declaration.
It allocates new contiguous FP32 buffers on gfx936, checks host scalar mode and
atomics_allowed without changing either, and calls
`rocblas_gemm_ex_get_solutions` twice (count/list). It does not run a GEMM,
initialize matrix data, enable TunableOp, execute a candidate or measure time.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_p0_enumerate_types.py
task_p0_observed=data/fc-out-p0/verify.OqHeTr
ls -lh "$task_p0_observed/rocblas-trace.log" "$task_p0_observed/rocblas-bench.log" "$task_p0_observed/dispatch.json"
task_p0_run=$(mktemp -d data/fc-out-p0/problem.XXXXXX)
task_problem_rc=0
python -B tools/fc_out_p0_enumerate_types.py --problem-run "$task_p0_observed" > "$task_p0_run/problem-solutions.json" 2> "$task_p0_run/problem-solutions.stderr" || task_problem_rc=$?
printf 'problem_query_exit=%s\n' "$task_problem_rc" > "$task_p0_run/exit-codes.txt"
printf 'P0 output: %s\n' "$task_p0_run"
cat "$task_p0_run/exit-codes.txt"
```

If the original server capture was moved, replace `task_p0_observed` with its
actual `verify.OqHeTr` location. Return the new printed directory. Indices from
this query establish metadata support for the new buffers and the captured
layout/scalars, not execution success, numerical agreement, the default
selected solution or PyTorch Tunable backend adoption. Those remain separate
verification gates, and R/A0/A1 must not start automatically.
