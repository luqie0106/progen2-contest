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

## Current validation boundary

Local syntax, shell syntax, four-load selection and mocked scheduling checks pass.
Synthetic pipeline fixtures verify positive auto-promotion, negative early stop,
per-load rollback, ABBA order and failure archiving. These are simple logic checks
without Torch inference. No real DCU Token, Graph or full-generation performance
result exists yet. Status: **BLOCKED on server execution**, not GO or NO_GO.
