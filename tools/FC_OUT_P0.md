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

## Single-candidate native control and strict numerics (separately authorized stage)

After `problem.Enu5Jp`, the user authorized continuation to a single-solution
control/numerics check. `fc_out_solution_check.py` explicitly requests **8880**,
one member of the target's 152 metadata-supported candidates. This choice is
for a reproducible control check, not a performance ranking. The script accepts
exactly one specified index and never searches or substitutes another one.

This is an independent synthetic M=8 diagnostic, not a model implementation or
full-model R/A0/A1. It checks at most six GEMMs:

1. Two original FP32 `F.linear` references must be finite and bitwise stable.
2. Two standard/default `rocblas_gemm_ex` calls must match that reference.
3. Only then, one explicitly selected solution is run, with one repeat only if
   its first output matches. The native default/selected calls use the same
   GEMM wrapper, input/weight pointers, C=D output address, private handle/stream
   and bias initialization; only the solution-selection arguments differ.

The metadata support query is repeated for the actual diagnostic buffers before
any selected execution. The existing DTK headers, library version, gfx936,
precision policy, pointer/atomics modes and prior capture are checked. The
script does not change global precision/BLAS preferences, enable TunableOp,
compile code, time calls, profile, load a model or test other candidates.

A bitwise difference stops the check. FP32 alone does not guarantee equivalence.
Results retain finite checks, differing-element count, maximum absolute and
relative errors, and CPU output tensors in `outputs.pt`. Synthetic equivalence
does not certify checkpoint weights, full logits or Token agreement.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_solution_check.py tools/fc_out_p0_enumerate_types.py
task_problem=data/fc-out-p0/problem.Enu5Jp
ls -lh "$task_problem/problem-solutions.json"
task_control=$(mktemp -d data/fc-out-p0/control.XXXXXX)
task_control_abs="$(pwd -P)/$task_control"
task_control_rc=0
PYTORCH_TUNABLEOP_TUNING=0 ROCBLAS_LAYER=3 ROCBLAS_LOG_TRACE_PATH="$task_control_abs/rocblas-trace.log" ROCBLAS_LOG_BENCH_PATH="$task_control_abs/rocblas-bench.log" python -B tools/fc_out_solution_check.py --problem-run "$task_problem" --solution 8880 --out "$task_control/check" > "$task_control/check.stdout" 2> "$task_control/check.stderr" || task_control_rc=$?
printf 'control_exit=%s\n' "$task_control_rc" > "$task_control/exit-codes.txt"
printf 'Output: %s\n' "$task_control"
cat "$task_control/exit-codes.txt"
```

Return this exact directory, including `check/result.json`, `check/outputs.pt`,
stdout/stderr, exit codes and native library logs. API request, return status and
log fields must be reviewed separately from internal kernel identity/fallback;
the script does not assert that it observed a kernel/GSU change. If the strict
check stops before candidate execution, do not rerun with relaxed tolerances or
another index. Tunable adoption and local module isolation are subsequent gates,
not automatically enabled by a passing synthetic native check.

## Reference-repeatability follow-up after `control.Ru02j7`

That control stopped after its two default references differed; solution 8880
was never executed. Do not classify this as a candidate failure. The next
bounded diagnostic only characterizes **eight default F.linear calls** with the
same synthetic inputs and existing precision/BLAS settings. It does not accept a
new tolerance, select a candidate, alter the strict native-check gate, time or
profile anything, or run a full model.

`fc_out_reference_repeat.py` reuses the exact synthetic input generator and
comparison function from the control probe. It records comparisons against the
first/previous output and output addresses, and saves all CPU outputs. A zero
process exit means finite characterization completed, **not** numerical
acceptance; `bitwise_stable_against_first` may still be false. Eight samples do
not establish a deterministic error bound or identify an atomic/GSU cause.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_reference_repeat.py tools/fc_out_solution_check.py
task_prior_control=data/fc-out-p0/control.Ru02j7
ls -lh "$task_prior_control/check/result.json"
task_reference=$(mktemp -d data/fc-out-p0/reference.XXXXXX)
task_reference_abs="$(pwd -P)/$task_reference"
task_reference_rc=0
PYTORCH_TUNABLEOP_TUNING=0 ROCBLAS_LAYER=3 ROCBLAS_LOG_TRACE_PATH="$task_reference_abs/rocblas-trace.log" ROCBLAS_LOG_BENCH_PATH="$task_reference_abs/rocblas-bench.log" python -B tools/fc_out_reference_repeat.py --control-run "$task_prior_control" --repeats 8 --out "$task_reference/check" > "$task_reference/check.stdout" 2> "$task_reference/check.stderr" || task_reference_rc=$?
printf 'reference_exit=%s\n' "$task_reference_rc" > "$task_reference/exit-codes.txt"
printf 'Output: %s\n' "$task_reference"
cat "$task_reference/exit-codes.txt"
```

Return this exact directory, including CPU outputs and library logs. No adaptive
retries or other solutions are attempted. Any future change to numerical
acceptance must be stated separately; the observed default spread is not an
automatic tolerance for a new solution.

## Separate API control from acceptance after `reference.CqfOIj`

Eight finite default calls had eight distinct bit patterns with identical logged
parameters and output addresses. This evidence does not permit a new numerical
tolerance or establish an error bound. Do not repeat the reference-only run.

The **explicit** `--api-control-only --reference-run ...` mode now allows the
already authorized fixed solution 8880 to be requested while retaining all
numerical differences. The original strict mode is unchanged. API-only mode:

- requires the completed, finite eight-call default-instability evidence and
  matching software/input configuration;
- uses the same finite-input/default/specified wrapper and one fixed index,
  fresh-buffer support check and fixed maximum of six GEMMs;
- stops on API errors or nonfinite outputs, never searches/retries another index;
- records default and candidate repeatability, and candidate versus native
  default differences, without introducing an allclose tolerance;
- always reports `numerical_acceptance=not_assessed`. Exit 0 means the finite API
  request sequence completed, not that the candidate is numerically accepted.

This validates only explicit native API request/return evidence. Library logs
must be reviewed, and internal kernel selection/fallback, Tunable adoption,
module isolation, logits/Token correctness and performance remain separate.

```bash
cd /root/progen2-contest
git status
git fetch origin codex/fc-out-p0-diagnostics
git switch codex/fc-out-p0-diagnostics
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_solution_check.py
task_problem=data/fc-out-p0/problem.Enu5Jp
task_reference=data/fc-out-p0/reference.CqfOIj
ls -lh "$task_problem/problem-solutions.json" "$task_reference/check/result.json"
task_api=$(mktemp -d data/fc-out-p0/api-control.XXXXXX)
task_api_abs="$(pwd -P)/$task_api"
task_api_rc=0
PYTORCH_TUNABLEOP_TUNING=0 ROCBLAS_LAYER=3 ROCBLAS_LOG_TRACE_PATH="$task_api_abs/rocblas-trace.log" ROCBLAS_LOG_BENCH_PATH="$task_api_abs/rocblas-bench.log" python -B tools/fc_out_solution_check.py --problem-run "$task_problem" --solution 8880 --api-control-only --reference-run "$task_reference" --out "$task_api/check" > "$task_api/check.stdout" 2> "$task_api/check.stderr" || task_api_rc=$?
printf 'api_control_exit=%s\n' "$task_api_rc" > "$task_api/exit-codes.txt"
printf 'Output: %s\n' "$task_api"
cat "$task_api/exit-codes.txt"
```

Return the entire new directory. No full model or performance test starts from
this mode, even when native API requests complete successfully.
