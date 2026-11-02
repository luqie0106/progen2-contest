# Load-specialized execution — frozen candidate

Base: `integration/fp32-optimized@3321e466a48562fc950f95c0ad7b91ebb06f97cc`.
Branch: `feat/load-specialized-execution`.
Control entry: unchanged `cross_module_gemm/solution.py`.
Candidate entry: `load_specialized_execution/solution.py`.

## Actual execution difference

The baseline has no independent faster Attention/MLP mode to select without
discarding integrated optimizations. This candidate adds one scheduling mode:
capture the original complete model Prefill, then replay it for new input IDs of
the same shape. Original 54 KV copies and greedy first-token selection follow;
the original cross-module full-step Decode Graph and its Python replay loop are
unchanged. No Bucket Attention, GPU-resident generation controller, new kernels,
weights, precision changes, token caching or timer changes.

The four explicit shapes are B1/P32/G256, B8/P32/G256, B4/P32/G512,
B4/P512/G64. Initially all select Prefill Graph + joined Decode Graph.
`PROGEN_LOAD_PLAN_MASK` contains one binary digit per load, default `1111`.
A zero selects the original Prefill + joined Decode Graph. Other shapes use the
original execution plan. Plans are selected once per request, outside decode;
Graph construction fixes all captured operations. Only the current Prefill shape
is retained, with a persistent input buffer and output tensors; new requests
copy fresh input IDs before replay. Request KV and decode state use the inherited
reset/allocate behavior. Capture failures stop; there is no fallback or retry.

## Frozen run policy

1. Unmodified control and candidate: complete public Tokens and Graph progression
   on all four loads. Same-shape public/other-input/public lifecycle plus return to
   Load 1 checks reuse, request independence, eviction and recapture. The other
   inputs are also compared to this run's control. Joined-decode observers are
   reused from existing tools. Candidate diagnostics require Prefill Python
   forward to disappear on reuse (one Prefill replay/request).
2. Existing `benchmark_inference.py`, unchanged full `generate()` timer:
   independent control/candidate processes, warmup=1, repeat=2, all four loads.
3. Exactly one per-load decision: reduction >=2% retains Prefill Graph. Every
   other load reverts to the original plan. No selected loads means NO_GO and stop.
   A changed mask gets a complete four-load Token/Graph gate before ABBA.
4. Selected mask: independent A1/B1/B2/A2, warmup=3, repeat=5, all four loads.
   Selected loads require >=2% aggregate reduction and both mirrored pairs
   positive. Every load requires regression <1%, including original-plan loads.
   Failure stops without tuning, outlier removal or retry.
5. Check current remote integration. If it advanced, BLOCKED pending a real
   combination and repeated four-load Token/Graph/screen on the new integration.
   Otherwise automatically repeat four-load Token/Graph and quick screen before
   premerge review. Selected loads again require >=2%, every load regression <1%.

The 2% and 1% thresholds are engineering gates, not official scoring or statistical
significance. GO means this session's protocol passed, never automatic integration
merge or an official score. `report.json` records the selected mask; keep that
mask for subsequent validation/use. Before accepting a result we will freeze the
selected default in a follow-up commit if it differs from `1111`.

## Running on BW

Fetch the delivered branch in `/root/progen2-contest`, extract
`tools/run_load_specialized.sh` from that exact commit, and invoke it with the full
SHA. The shell script creates a detached worktree under
`/public/home/xdzs2026_b0651/results/load-specialized.XXXXXX/code`, links local model
assets, checks the code, and runs all authorized stages without changing the
original checkout's branch or files. Use the normal Torch 2.4.1 / HIP 6.1.25065
environment on gfx936 and a free device. Sources are checked once at session
start; loaded native extension/library identities are recorded per process and
compared outside all timers. No Profiler or tuning is enabled.

The script prints `SESSION=` and `ARCHIVE=`. Return that exact `.tar.gz` and
`evidence/report.json`. Raw Benchmark times, Tokens, Graph diagnostics, logs,
runtime identities, process exit codes and partial failures are retained.
`tools/check_load_specialized.py --evidence <this-session>/evidence` checks saved
results without inference. The shell script performs it automatically on a
completed run. No automatic selection of old result directories.

## DCU closure — 2026-11-02, WjSsAZ

Decision: **NO_GO**. Execution SHA:
`2a24496d8e3d90af927c4536e314c2bebc373485`.
Actual runtime: Torch 2.4.1 / HIP 6.1.25065 / gfx936.
Control remains the unchanged `3321e466` cross-module entry.

| Load | Initial screen reduction | Formal A mean (s) | Formal B mean (s) | Formal reduction | Formal plan |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 2.260154% | 1.772275 | 1.766031 | 0.352346% | Prefill Graph + original joined Decode Graph |
| 2 | -0.375377% | 2.308228 | 2.307733 | 0.021418% | Original plan |
| 3 | 0.598304% | 4.326569 | 4.293018 | 0.775449% | Original plan |
| 4 | 0.157061% | 0.640008 | 0.649245 | -1.443326% | Original plan |

Reduction is `100*(1-B/A)` from full generate times, without Profiler. Initial
screen used warmup=1/repeat=2 per process; only Load 1 reached 2%, so the single
selected mask was `1000`. Formal A1/B1/B2/A2 used warmup=3/repeat=5 per process,
giving 10 measured samples per side/load. Load 1 failed the >=2% formal gate and
its second mirrored pair was negative. Load 4 exceeded the 1% regression tolerance
even with the original execution plan; this measurement is not proof of its root
cause or statistical significance. No samples were discarded or repeated.

All four complete public Token/Graph gates passed for the original control,
initial all-Graph candidate and selected `1000` candidate. Each gate included 15
full requests covering other-input reuse and return-to-Load-1 recapture. Both
formal candidate processes actually executed Prefill Graph only for Load 1;
all loads retained joined decode (108 observed calls across warmups/capture,
zero old QKV/MLP calls per capture). All 80 formal measured requests matched the
public reference exactly: 92,160/92,160 tokens. Graph/storage reuse and device
progression passed. All nine worker exit codes were zero; runtime/native binary
identities matched across workers. Server offline check passed. Local review
recomputed screen and formal results from raw Benchmark files and checked saved
Token/Graph evidence; it is not a new hardware run.

Formal failure stopped the experiment. Premerge checks were **not run**; no new
candidate, retuning, retry or integration/main merge followed. Keep the original
integration plan for all loads. The experimental entry remains opt-in and keeps
its original `1111` default so the measured source is preserved; do not promote
that default or the rejected `1000` mask.

Original archive: [load-specialized.WjSsAZ.tar.gz](load-specialized.WjSsAZ.tar.gz).
Local recomputation: [REVIEW_WjSsAZ.json](REVIEW_WjSsAZ.json).
The archive preserves per-request diagnostics, raw per-iteration Benchmark times,
environment/native identities, logs, execution SHA and exit codes, including the
server's original paths. Review used a read-only path mapping for those paths
after extraction; the original archive was not rewritten.
