# Phase 2 — one candidate, A

Status: mathematically legal, prototype selected; hardware acceptance pending.

From installed grouped weights create `Wj = cat([Wqkv, Win], 0)` exactly once.
Do not mutate any original parameter. `z = F.linear(x, Wj)` has FP32 outputs;
`qkv = z[..., :4608]` in grouped q,v,k order and
`u = z[..., 4608:] + bin`. Existing joint RoPE/KV/math SDPA/out_proj consume
qkv; unchanged custom GELU and the ORIGINAL prebound native fc_out plan consume u.
Keep `(attention + mlp) + h`. No second LayerNorm or residual input is invented.

Change only direct decode _step, derived by two audited AST replacements from
the frozen parent. All Graph capture/replay/lifecycle/generate and prefill paths
are inherited unchanged. A source hash and exact AST match reject source drift.
No runtime fallback, algorithm tuning or candidate variants. Native fc_in is
replaced by joined ATen GEMM; native fc_out retains its existing plan/route.
A changed rocBLAS solution for the larger N and bias epilogue may change rounding.

Candidate B rejected: QKV already fully merged/grouped; row reordering alone
would duplicate prior work. Candidate C deferred: no additional justified win;
output-projection concatenation changes reduction and offers no reduced payload.

Before performance: actual control decode x from all 27 blocks, B1/B8 public
prefixes and public reference histories at beginning/mid/end positions. Save
x and reference/candidate outputs as int32 bit views (.pt), plus shapes/strides,
pointer identity and exact/absolute/relative comparisons. Use existing operator
screen tolerance rtol=1e-4, atol=1e-5, finite FP32, both projection slices and MLP
output; any failure stops. This is a local tensor gate, not full-model acceptance.
The diagnostic replay can be uncaptured to observe actual tensors, with graph
screen and Token checks following separately; never time observers.

After the local gate, run ONE separate full four-public-load Token/Graph gate.
Only after all exact Tokens, finite final logits, device progression and joined
capture paths pass, screen full Graph B1/L32/G256 and B8/L32/G256. No expected prefill
improvement, so B4/L512/G64 is not an automatic extra experiment. Unchanged
Benchmark warmup=1/repeat=2, independent processes A then B (not formal ABBA).
Any token mismatch stops. Record request diagnostics (G-1 Graph replays), setup,
capture, allocated/reserved peaks and runtime environment outside timed calls.
GEMM counts above are structural until actual runtime instrumentation verifies
joined calls and no old QKV/native fc_in calls in direct decode. Device GEMM time
must be reported unavailable unless measured with the existing profiler separately.


## Restricted Gate 1 review / READY_FOR_DCU (2026-11-02)

Existing Benchmark, control sources, public cases and shared numerical comparator
are unchanged. Frozen comparator: rtol=1e-4, atol=1e-5, finite FP32. No tuning,
ABBA, fallback, alternate candidates or integration merge is authorized.
Performance screen keeps its existing >=1% reduction and separated two samples
on BOTH loads rule; otherwise stop without promotion or retuning.

The persistent joined-weight lists own all captured weight storage. QKV slices
retain the joined output storage through normal Tensor view ownership; the bias
add creates the MLP activation buffer. Graph temporary addresses belong to the
inherited CUDAGraph private pool. No weights are replaced or resized after capture.
Original params/native plans remain present for unchanged prefill. These are
static lifetime checks, not successful device-capture evidence. Custom GELU,
RoPE, SDPA and `(out + mlp) + h` remain unchanged.

Local checks: source/AST guard, prerequisite-rejection fixtures, CPU toy FP32
B1/B4/B8 whole-step logits/state, syntax and diff whitespace passed. CPU Torch
2.15.0 is not the frozen Torch 2.4.1/HIP environment. Target DCU is not available
in this local session. No hardware numerical/Token/Graph/performance result exists.
The task stops at READY_FOR_DCU; this is not a numerical or performance GO.

Execution handoff below requires an operator-reserved exclusive device window.
Stop on any device competition; retain this exact session's partial files and
exit codes. The flag records the operator assertion, not automatic device isolation.
No device polling or automatic retries. No profiler is needed for this quick gate;
GEMM device time remains unavailable. Peak memory is recorded outside timed calls.

This change is locally committed only; remote does not yet contain this prototype
until an authorized push is completed. Do not run the pull below before that sync.
Then run in Bash, filling the exact delivered commit SHA:

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/cross-module-gemm
git pull --ff-only origin feat/cross-module-gemm
EXPECTED_SHA='填写交付的完整提交SHA'
test "$(git rev-parse HEAD)" = "$EXPECTED_SHA"
test -z "$(git status --porcelain --untracked-files=no)"
ls -lh cross_module_gemm/solution.py tools/cross_module_gemm_worker.py tools/review_cross_module_gemm.py

# Only after the operator confirms exclusive gfx936 ownership.
set -euo pipefail
export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
export PROGEN_QK_JOINT_ROPE=1 PROGEN_QKV_GROUPED=1
RUN_DIR="results/cross-module-gemm/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
run_phase() {
    local name="$1"; shift
    ps -eo pid,ppid,stat,etime,args > "$RUN_DIR/$name.processes.txt"
    set +e
    "$@" > "$RUN_DIR/$name.log" 2>&1
    local rc=$?
    set -e
    printf '%s\n' "$rc" > "$RUN_DIR/$name.exit-code"
    cat "$RUN_DIR/$name.log"
    test "$rc" -eq 0
}
run_phase local python -u tools/cross_module_gemm_worker.py --mode local --out "$RUN_DIR/local" --exclusive-window
run_phase tokens python -u tools/cross_module_gemm_worker.py --mode tokens --gate "$RUN_DIR/local" --out "$RUN_DIR/tokens" --exclusive-window
run_phase A python -u tools/cross_module_gemm_worker.py --mode screen --side A --gate "$RUN_DIR/local" --tokens "$RUN_DIR/tokens" --out "$RUN_DIR/A" --exclusive-window
run_phase B python -u tools/cross_module_gemm_worker.py --mode screen --side B --gate "$RUN_DIR/local" --tokens "$RUN_DIR/tokens" --out "$RUN_DIR/B" --exclusive-window
run_phase review python tools/review_cross_module_gemm.py "$RUN_DIR"
# Read only this explicit session. Never select an older result automatically.
printf 'EXACT_SESSION=%s\n' "$RUN_DIR"
```


## Authorized formal follow-up (supersedes the earlier no-ABBA scope)

The user now authorizes formal A1/B1/B2/A2, fresh independent processes,
warmup=3/repeat=5, followed by premerge preparation only if all gates pass.
Actual DCU execution is performed by the user; this session prepares/tests/pushes
commands locally. No integration/main merge is authorized.

`tools/cross_module_gemm_abba.py` reuses the unchanged original Benchmark and
candidate kernels. One four-load ABBA covers formal performance and four-load
Token/Graph validation, avoiding a second redundant four-load performance run.
Accepted Gate 1 local numerical and full Token evidence from 99daa135 is reused
only after verifying every original runtime/numerical/timing source remains
identical; only experiment observers/tests/launcher may change.

Before new measurements, freeze: every load must have >=1% aggregate mean time
reduction, both mirrored B1/A1 and B2/A2 means faster, and max(all 10 B samples)
< min(all 10 A samples). All 80 measured samples are retained. All measured
Tokens must match, Graph captures must use the joined path, and measured calls
must preserve Graph object/capture count/KV addresses. Any load failing blocks
premerge promotion. No repeats, outlier removal, profiler or parameter search.

The launcher saves process order/exit codes, actual runtime/library identities,
full per-load samples and raw outputs. `--exclusive-window` is the operator's
assertion of an exclusively reserved BW DCU for the complete session; process
snapshots alone do not prove device isolation. On competition, stop and preserve
the incomplete session rather than restarting/selecting samples.

Current remote integration checked for this follow-up remains e594d9d. Separate
Graph bucketing/prefill branches are not silently imported as controls. After
formal success, fetch again before an exp/cross-module-gemm-premerge true merge
and perform its own complete integration validation; this has NOT happened yet.


## Accepted formal evidence and current premerge state

Formal execution: a086147c3fbaff58743f362681fda9aa2600d336.
Explicit session: cross-module-gemm-abba.a086147.LKdDSD/session.
Independent offline replay of the saved four-process evidence: FORMAL_ABBA_PASS.
Four-load time reductions: 8.637321%, 4.763613%, 7.514597%, 5.534871%.
All 80 measured samples retained; all measured Tokens/Graph checks passed.
Torch 2.4.1, HIP 6.1.25065, gfx936, highest/TF32=false, TunableOp disabled.
This is incremental versus full_step_graph, not baseline or official contest score.
Raw archive: abba-a086147.LKdDSD.tar.gz; SHA256 2d089cc1d6e1cca635737847ead2cfe239be9a640005731ad7b662f3c6a9a83b.

Premerge branch: exp/cross-module-gemm-premerge.
Latest fetched integration: e594d9d84a5ae4e79c0eb0bb8d5f8021b462778f.
Real two-parent merge: b9fd72bf2e24a3219900aef6259ce65d7eb139fa.
Runtime paths remain identical to the accepted formal execution. Entry for the
premerge candidate is cross_module_gemm/solution.py; full_step_graph/solution.py
remains the matched latest-integration control. Full-step Graph, grouped QKV,
joint RoPE, custom GELU and native fc_out remain enabled; joined GEMM intentionally
replaces native fc_in only in decode. Prefill is unchanged.

PREMERGE_HARDWARE_VALIDATION: NOT_RUN. A true merge is not hardware acceptance.
The existing ABBA launcher now accepts the isolated premerge branch and requires
--formal-prerequisite plus --integration-sha before a fresh complete four-load
integration validation. It verifies the real merge parents and unchanged runtime
sources, then enforces the same numerical/Token/Graph/performance policy.
No integration/main update is performed. Do not label this merge-ready until
that new validation passes.

Server output policy from this point: all new work/output under
/public/home/xdzs2026_b0651/results/. At termination, archive required session
logs, exit codes, environment/source identities and raw samples as .tar.gz,
including partial failure evidence. Do not delete or relocate prior sessions.


## Final decision: PREMERGE_VALIDATION_PASS (2026-11-02)

This section supersedes the earlier NOT_RUN status. Actual execution:
fb7065b9db90fcd1b02b5f8185ab62c6b0187157 on exp/cross-module-gemm-premerge.
Session: /public/home/xdzs2026_b0651/results/cross-module-gemm-premerge-pin.1Cixgw/session.
Archive: premerge-fb7065b.1Cixgw.tar.gz; SHA256
82bd1e2cad8b21137bd46d7975eadbcf1949d7e4145e08b5053621dc1eb74c25.

Independent offline review of all raw samples and outputs passed; all process,
precheck, review and overall exit codes are 0. Saved complete execution source
identity matches fb7065b. All four loads passed exact public Tokens, Graph
capture-path/progression and no measured recapture/reallocation checks.
All 80 measured samples are retained. Per-load full-generation reductions versus
full_step_graph: B1/L32/G256 6.275360%; B8/L32/G256 4.098986%; B4/L32/G512
8.803671%; B4/L512/G64 8.133682%. Each load satisfies >=1% mean reduction,
both mirrored comparisons positive and max(all B)<min(all A).

All four workers directly loaded the original Gate1 binary at
/public/home/xdzs2026_b0651/cross-module-gemm-99daa135/.cache/torch_extensions/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so,
SHA256 a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10.
Both the pin records and unchanged same_model checks verify the same hash.
This acceptance covers the verified-artifact loading mode, not a newly rebuilt
JIT binary. No model/Benchmark/numerical threshold changes were required.

Recommendation: merge this premerge branch into the validated target
integration/fp32-optimized@e594d9d, retaining the verified native artifact for
reproduction. No more GPU tests are needed for this candidate against that target.
No integration/main merge has been performed. Different future integration
combinations require their own combined validation; incremental gains are not added.
