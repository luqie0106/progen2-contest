# fc_out P0 diagnostics

Diagnostic scripts live in `tools/`; generated logs live in the ignored
`data/fc-out-p0/`. Inventory and metadata modes inspect capabilities; opt-in
control modes request one fixed, previously supported solution. All modes
preserve model/runtime files and avoid automatic tuning/search, dependency
compilation, profiling and performance timing. Only opt-in `--model` runs a
bounded real-model short window; it does not run full contest workloads.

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

## TunableOp native-route check after `api-control.CaB6FO`

Native `gemm_ex` accepted two `algo=1,index=8880` requests, returning success and
finite outputs. Numerical acceptance and internal kernel identity remain
unverified. The next isolated probe tests whether **PyTorch TunableOp** can send
that same fixed request to rocBLAS. It never searches, times, profiles, runs a
full model, installs dependencies or selects another index.

`fc_out_tunable_check.py`:

1. Validates the actual native proof, target library/version, software, gfx936
   and installed Tunable C++ header schema. Unknown/missing schema stops, without
   guessing another key or index.
2. Uses a private bootstrap file with search disabled and rocBLAS candidates only;
   a Default-scoped call constructs this process's validators.
3. Builds a private table using those actual validators and one fixed entry
   (`Gemm_Rocblas_8880`). The key is derived from captured BLAS parameters and
   checked installed schema; successful readback alone is not dispatch proof.
4. Executes five independent synthetic Linear calls: disabled reference,
   enabled Default, enabled fixed candidate twice, disabled restored reference.
   Each scoped enable is restored in `finally`; all differences and CPU outputs
   are retained. No numerical tolerance is introduced.
5. After process exit, `--review-run` only reads logs. It requires the exact
   `sgemm,sgemm,gemm_ex(index8880),gemm_ex(index8880),sgemm` sequence and matching
   parameters/pointers/states. Wrong keys/fallback are not silently accepted.

A successful review establishes host API routing and disabled-call restoration
for this serial standalone probe. It does not establish internal kernel identity,
absence of library-internal fallback, full-model fc_out isolation, concurrent
safety, numerical acceptance or speed. Validators/results remain cached until
process exit; flag restoration is not a full in-process cache rollback.

```bash
cd /root/progen2-contest
git status
git fetch origin codex/fc-out-p0-diagnostics
git switch codex/fc-out-p0-diagnostics
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/run_fc_out_p0.sh tools/fc_out_tunable_check.py
bash -n tools/run_fc_out_p0.sh
bash tools/run_fc_out_p0.sh --tunable data/fc-out-p0/api-control.CaB6FO
```

Return the entire new directory. `probe_exit=0` is not sufficient; inspect the
separate `route_review.json`. Numerical acceptance stays `not_assessed` even
with both exits zero. Keep the existing root `tunableop_results0.csv` untouched.

### Result-manager side-effect correction

Upstream 2.4.1 `get_results()` initializes the result manager, which opens its
configured file in append mode even if TunableOp is disabled. Thus an empty
result file is not evidence that tuning ran. Prior inventory wording calling
this entirely read-only was too strong. The inventory now skips `get_results`;
the active diagnostic explicitly confines manager files to the new output
folder. Its private empty bootstrap file may be created, intentionally.

## Serial module-scope check after `tunable-control.yn2m9D`

The target passed private-table loading and the five-call native-route review
after changing the CSV writer to LF. Two requests reached `rocblas_gemm_ex`
with index 8880, and the disabled call returned to `rocblas_sgemm`. This confirms
API routing, not internal kernel identity, numerical acceptance or model isolation.

`--isolation <native-run> <passed-tunable-run>` adds a bounded **synthetic**
module-scope probe. Two distinct modules share the same FP32 weights, bias and
M=8 input, giving the non-target peer the exact same table key as the target.
Only the target's `forward` enables Tunable; it disables it in `finally` before
returning. The peer remains an ordinary `nn.Linear`. No model is patched.

The probe performs eight GEMMs, with the exact expected sequence:

|Phase|Module|Expected native API|
|---|---|---|
|reference|same-shape peer|sgemm|
|tunable_default|target scope, table not loaded yet|sgemm|
|peer_before_candidate|same-shape peer, table loaded|sgemm|
|tunable_candidate|target scope|gemm_ex, index 8880|
|peer_between_candidates|same-shape peer|sgemm|
|tunable_candidate_repeat|target scope|gemm_ex, index 8880|
|peer_after_exception|same-shape peer|sgemm|
|restored_default|same-shape peer|sgemm|

Before `peer_after_exception`, the target raises a deliberate exception after
enabling Tunable but **before Linear/GEMM**. The probe requires propagation and
restoration to disabled; it does not induce or claim recovery from a device
fault. Prior native and Tunable proofs are required and rechecked. Search stays
disabled; the same one fixed index is requested twice. No timing, profiling,
tolerance changes or full-model generation are performed.

Pull the diagnostic branch and run on the DCU server. If the previous LF fix is
still an uncommitted server edit, first verify that it is exactly that one-line
change and remove only that temporary change; this branch now includes the fix.
Stop for any other tracked edits or pull conflict; do not reset or auto-stash.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_tunable_check.py tools/check_fc_out_scope.py tools/run_fc_out_p0.sh
python -B tools/check_fc_out_scope.py
bash -n tools/run_fc_out_p0.sh
bash tools/run_fc_out_p0.sh --isolation data/fc-out-p0/api-control.CaB6FO data/fc-out-p0/tunable-control.yn2m9D
```

Inspect `exit-codes.txt` and `route_review.json` in the newly printed directory.
Successful review confirms serial same-shape peer isolation at the API level
for these two synthetic modules only. The Tunable context is process-global;
this is not a concurrency guarantee, cache rollback or full-model fc_out proof.
Actual checkpoint activations/weights and short logits/Token comparisons remain
subsequent gates. Do not start performance R/A0/A1 from this result alone.

## Real checkpoint and short logits/Token diagnostic after `module-isolation.Cnec0O`

That DCU run passed the eight-call native review, including same-shape peers and
the pre-GEMM exception restoration. The next `--model` mode loads the original
FP32 **baseline**, not the optimized integration entry. It temporarily wraps
only the actual `transformer.h.0.mlp.fc_out` module, preserving its parameters
and original forward and removing the wrapper/hooks in `finally`.

The fixed workload is `load2_b8_l32_g256` shortened to **8 tokens**. This gives
one B8/L32 prefill and seven B8/L1 decode calls. Only that target's decode calls
request 8880. Prefill, all other fc_out layers, fc_in, attention projections and
lm_head remain disabled/default; every actual Linear entry/exit checks the flag.
Unknown shapes, strides, types or prior proof/schema/environment differences
stop the diagnostic rather than selecting another path/index.

There are five independent, untimed short generations:

1. Reference: all native requests are Default. The target's first decode call
   briefly enables Tunable with an empty private table to register live validators.
   This is explicitly recorded; no fixed candidate is loaded until this generation
   completes. The call's real input, checkpoint weight/bias and output are saved.
2. Default repeat: the fixed table is present but Tunable stays disabled everywhere.
3. Candidate free generation: only layer-0 fc_out decode requests 8880 (seven calls).
4. Candidate shared history: reuse `diagnose_precision.capture` to save the actual
   candidate logits before forcing the reference greedy tokens downstream. Its
   forced token equality is **not** independent Token agreement (seven requests).
5. Restored default: Tunable disabled everywhere, with the temporary wrapper still
   observing the same default calls.

Finally, the captured real activation is replayed through the same target with
the same checkpoint weights, twice Default and twice fixed 8880. This adds only
four target calls; selected requests total **16**, with no search or retries.
All default/candidate/repeat differences are retained. No new tolerance is set;
the observed default spread is not an acceptance envelope.

The offline reviewer matches every actual fc_out **decode** call to the native
BLAS log in order, including pointers, FP32 types, dimensions, LD, scalars and
C=D. It requires exactly 16 fixed requests, none in prefill/other modules, full
Linear entry/exit coverage and restored forward/global flags. Internal kernel
identity/fallback and concurrency remain outside this API-level proof.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_model_check.py tools/check_fc_out_model.py tools/run_fc_out_p0.sh
python -B tools/check_fc_out_model.py
bash -n tools/run_fc_out_p0.sh
bash tools/run_fc_out_p0.sh --model data/fc-out-p0/module-isolation.Cnec0O
```

The runner automatically reviews the newly created directory after probe exit 0.
Return that exact directory including `route_review.json`, native logs and all
`check/` files. `real_target.pt` includes approximately 38 MB of target weights;
`model_captures.pt` retains five short logits/Token captures and
`real_replays.pt` retains four outputs. `first_divergence.json` and
`shared_history_logits.json` reuse the existing precision-report logic.

Both exits zero mean the diagnostic and API review completed, not numerical
acceptance. Short free-generation agreement covers only **64 tokens**, only this
one modified layer and baseline runtime, with no official/full-workload or
optimized-integration claim. `numerical_acceptance` remains `not_assessed` even
if all 64 match. Do not start performance R/A0/A1 automatically.

## All-layer M8 decode diagnostic after `model-check.gGdH0c`

The single-layer real-checkpoint run passed native review and free-generation
agreement for 64/64 tokens. `--model-all` requires both that exact successful
single-layer run and the earlier module-isolation proof, rechecks their native
logs and linkage, and compares actual model source hashes and fc_out paths.

This opt-in mode wraps every actual `ProGenMLP.fc_out` while keeping the same
FP32 baseline, B8/L32 input, 8-token window, five generation phases and four
layer-0 same-input replays. Each wrapper closes over its own original forward.
Only M8 decode in the two candidate generations enables Tunable. All prefill,
the reference/default-repeat/restored phases, fc_in, attention projections and
lm_head stay on Default. The first reference still has exactly one layer-0
Default bootstrap call; no candidate table is loaded until reference completes.

For the verified model's 27 fc_out layers, expected fixed requests are
`2 * 7 * 27 + 2 = 380`. The reviewer derives the count from actual target paths,
requires the target set to equal all actual fc_out paths, and rejects a missing
layer, an unexpected default decode, or a fixed request in prefill/other modules.
All wrappers and hooks are removed in `finally`; original parameters and source
files are preserved. Native decode/replay coverage remains 949 calls for this
model. Replay still characterizes only the captured layer-0 input/weight/output;
the all-layer effect is observed in model logits and independent free tokens.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin codex/fc-out-p0-diagnostics
git rev-parse --short HEAD
ls -lh tools/fc_out_model_check.py tools/check_fc_out_model.py tools/run_fc_out_p0.sh
python -B tools/check_fc_out_model.py
bash -n tools/run_fc_out_p0.sh
bash tools/run_fc_out_p0.sh --model-all data/fc-out-p0/module-isolation.Cnec0O data/fc-out-p0/model-check.gGdH0c
```

Return the newly printed `model-all-check.*` directory, including all `check/`
files and `route_review.json`. The runner performs the offline review itself.
Phase logging now includes model loading, and the output directory is printed
before model inference starts. Both exits zero remain diagnostic completion
and API routing evidence, with numerical acceptance `not_assessed`, no timing,
no search, no full-workload/integration acceptance and no automatic performance
R/A0/A1. M1/M4 and other shapes are outside this mode.
