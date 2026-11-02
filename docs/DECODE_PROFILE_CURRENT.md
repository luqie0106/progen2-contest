# Premerge Decode timing and graph profiling

Frozen computation: `aa391b66ee79db241e5aca3e4d20dd5df660fed0`,
`exp/graph-dataflow-premerge`, integration ancestor `3321e466`.
Actual entry: `graph_dataflow_fusion/solution.py`, inheriting
`cross_module_gemm.solution.Solution` and `full_step_graph.solution.Solution`.
No model/kernel/FP32/Benchmark/public-data changes.

Run `python -u tools/run_decode_profile_current.py --out <new NFS directory>`
from an isolated checkout with the existing model and NFS caches linked/configured.
`launch_decode_profile_current.sh <existing premerge workspace> <new NFS run directory>`
sets those paths, reuses the existing native `.so` directly without JIT, seeds a
private Triton cache, records launch failures and produces an uncompressed outer `<run directory>.tar` evidence pack.
The run parent, all generated result files/directories and archives are set to
`777` on both successful and failed exit; archive members retain those modes.
Symlink targets (including source model assets) are not chmodded.
If the extension cache was configured elsewhere, retain `TORCH_EXTENSIONS_DIR`
or explicitly set `DECODE_PROFILE_NATIVE_SO` to the accepted existing artifact.
The original workspace and its caches are only read; no test runs there.
Use the same activated Python/toolchain environment as the premerge experiment.
Do not run until the DCU is available. There is no automatic retry or ABBA.

Sequence:

1. `run_graph_dataflow.py --premerge --combination-only`: reuse the existing
   `graph_dataflow_worker.py --mode screen --side B`. Four loads, one full warmup
   and two full measured generates per load, unchanged Benchmark timer and exact
   reference comparison. Existing Graph progress/finite checks and compile guard
   remain. No historical Kernel Gate, no old Gate archive dependency, no control
   side and no performance-improvement threshold. Nonzero exit stops everything.
2. Separate unprofiled processes for B1/L32/G256 and B4/L32/G512, first continuous
   windows, then single-step event windows. Every process performs a full warmup
   of its exact capacity and then a complete real fixed-input generate.
3. Separate Torch CPU+DCU profiler processes for the same loads, real Graph replay
   window only. Full warmup/capture and prefill are outside profiling. No hooks
   or rewritten decode loop. Raw Chrome trace is always exported for this short
   window because kernel visibility is the question under investigation.

The tools replace the *Python graph object reference* temporarily with a proxy;
its replay method calls the original graph exactly once on every original loop
iteration, and the original object is restored after generate. No model state
or generated token is replaced. Each complete observed generate is checked
against the unchanged reference and Graph progress checks.

Default window: zero-based replay indices 64..79 (16 real full decode steps),
with the original G256/G512 capacity. At entry, drain preceding work. CPU wall
is measured with perf_counter; HIP events use torch.cuda.Event on the current
stream, with completion synchronization at window exit. The continuous run has
only boundary events; the separate single run adds a pair per replay, without
synchronizing every step. Those per-step samples therefore include instrument
perturbation. Host submit samples wrap only original graph.replay calls.
CPU submission and device execution overlap; do not add them or interpret host
submission duration as device latency. Boundary events/observer/synchronization
also perturb the otherwise real execution. Stage 1 is the complete-generation
performance reference; instrumented request wall time is labeled diagnostic.

Request start -> first replay is separately recorded in host time and HIP event
time. It includes reset, input setup, prefill, KV copies and first-token/state
preparation. It is not a pure model-prefill latency. The first output token is
from prefill; the remaining G-1 tokens are replayed. No capture occurs in the
observed generate; Graph diagnostics validate this through the existing checks.

`summary.json` combines four-load full-generation raw seconds, ordinary window
measurements and separate profiler category totals. `request.json` preserves
outputs, boundaries and Graph diagnostics. Worker `native-reuse.json` records the actual extension path/SHA.
Worker `environment.json` and
`runtime.json` reuse existing runtime validation/library records. Execution SHA
and only changed paths relative to the frozen base are recorded once; no full
repository hash audit. Every subprocess has a log and exit code. All available
results are packed as `<out>.tar` even on Python exceptions or Ctrl+C.
SIGKILL, machine loss and NFS failure cannot guarantee final packing.

Device accounting uses explicit kernel/memcpy/memset trace activity types,
excluding CPU functions and device annotation scopes. Only device activities whose
explicit correlation matches a unique `hipGraphLaunch` runtime event are counted;
observer/event instrumentation outside those launches is excluded and counted
separately. This identifies real graph work without guessing kernel/module roles. CSV keeps full names,
counts and cumulative duration. Interval union is also reported, separately
from cumulative duration and plain timing. Named softmax/attention, LayerNorm,
GELU/residual functors and explicit copy/layout/RoPE-cache kernels provide
limited semantic evidence. Matrix kernels are deliberately unresolved between
Linear and Attention; unknown functors are retained as other. No name/time
heuristic assigns a kernel to a layer or matrix shape. Graph replay may expose
no kernels or incomplete activities on this vendor Kineto build: the summary
flags this explicitly. A low count is flagged against a conservative 27 kernels
per step minimum; exceeding this is **not proof of complete graph coverage**.
Installed ROCm profiler executable paths are inventoried, not installed or
silently substituted. If Kineto cannot expose graph internals, this run cannot
conclude a GEMM-versus-Attention split; raw trace and tool inventory support a
specific follow-up. Never classify hipGraphLaunch as one device kernel.

Do not rank optimization directions automatically from unresolved matrix time.
Review plain window device/wall/host submission first, then dominant *known*
kernel groups and unresolved coverage. Kernel cumulative time is neither an
end-to-end breakdown nor a promise of potential speedup. Any later proposed
multi-token-graph bound must account for host/device overlap and synchronization.
No current DCU numbers or optimization recommendations have been asserted.

Local checks: `python3 tools/check_decode_profile_current.py` (CPU simulation of
window boundaries, overlap accounting, screen-only routing, failure stop/archive),
Python syntax checks, and `git diff --check`. These do not validate DCU timing,
graph kernel visibility, correctness on hardware or performance.
