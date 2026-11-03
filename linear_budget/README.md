# Load2/3 linear-budget diagnostics

Question: can the currently measured FP32 path approach 0.4s for Load2 and 0.9s
for Load3? This tool collects evidence; it does not claim feasibility or optimize
inference. Only this directory is added relative to `bb6274b`. The user decision
allowing Load2/3 merge but excluding Load1/4 remains unchanged. No default entry,
candidate computation, benchmark, frozen performance gate or historical result changes.

## Fixed session

`python linear_budget/run.py` launches two fresh processes, with no retry:

1. Original `tools/benchmark_inference.py`, current `load23_scoped` entry,
   Load2/3 only, 3 warmups and 5 measured full generations with exact public
   Token checks. Timer and output rules are unchanged. This is a fresh anchor,
   not a new four-load Merge decision or a comparison against another candidate.
2. Diagnostic probe: verify strict FP32/HIP gfx936; capture actual eager control
   trajectory inputs for all 27 layers at positions32/159/286 (Load2) and
   32/287/542 (Load3). All full eager outputs must match public references.
   The device-position CPU reads, clones and hooks are sampling-only. Reject
   clones that change strides. Remove all temporary observers before timing.

For each position, measure four single-sweep Graphs: joined across layers0–26,
out_proj across layers0–26, native fc_out across layers0–26, and all three in
per-layer execution order. Every callable is the current actual implementation;
inputs come from that layer/position. No substitute GEMM, random input or single
hot-layer loop is used. Warm 5 calls, capture one sweep, warm3 replays, collect
all20 event samples. Inputs/outputs of the isolated linear calls are independent
sampled tensors: this does not preserve full-model activation dependencies.

Then restore real Graph generation and require full public output equality.
Measure one real full-step replay at each position, restoring its actual input
token, position, counter and visibility before each event interval. Every replay's
next Token must equal the validated actual trajectory. Keep KV shapes/addresses;
past prefixes are the real trajectory. Twenty repetitions are diagnostics of a
fixed state, not another complete-generation benchmark.

Finally measure two fixed FP32 buffer sizes (512MiB and2GiB): ordinary device copy
and a Triton read/reduction in which all source elements contribute to checked
outputs. Keep all20 event samples for each size/kind. Copy reports logical2N bytes;
read/reduction reports logicalN input bytes, separately recording its small output.

The two processes record actual model/tokenizer/native/library/environment and
entry-source identities, compare them with each other and the prior accepted
runtime, and stop on drift for inspection. Read-only `rocm-smi --json` snapshots
are saved before/after each process if available; no device settings are changed.
Snapshots do not prove exclusivity or capture all within-run thermal/clock changes.

## Interpretation limits

- Events measure stream elapsed spans, including possible submission gaps, not
  summed kernel busy time. Operator Graphs and full-step Graph differ in dependencies,
  intermediate storage, working sets and cache reuse. Do not add isolated sweep
  times as full-model attribution, compute precise Amdahl fractions from them,
  or call the stripped linear sweep a rigorous lower bound.
- Weight bytes are actual logical FP32 weights: joined, out_proj and fc_out over
  27 layers. Dividing by event time gives logical weight throughput, not physical
  HBM traffic. Hardware counters, occupancy and cache-residency measurements are
  NOT_MEASURED. Read/copy references are achieved microbenchmark throughput, not
  a hardware maximum or the bandwidth necessarily available to inference.
- The target model `(G-1)*weight_bytes / target_seconds` assumes all those weights
  are read from HBM once per Decode step. Its streaming-time estimates omit KV,
  activations, prefill and other computation. They are conditional models, not
  proof that a target is possible/impossible. The complete-generation average
  per-token budget includes prefill and must not be called a kernel budget.
- Kernel internals are unchanged. Successful numeric checks cover the saved
  public trajectories, not all inputs or every intermediate's bitwise equality.
  DIAGNOSTIC_COMPLETE is not PASS/GO for Merge.

## Local checks and evidence

`python linear_budget/check.py` checks real observer restoration on CPU dummy
modules (including exceptional exits), raw completeness/failure cases and JSON
recomputation. It does not compile or execute GPU kernels. Run on an exclusive
server DCU, then send the printed `EVIDENCE_TAR` package. Every success/failure
is archived under `/public/home/xdzs2026_b0651/results/` with777 permissions.
Offline review: `python linear_budget/run.py --review /absolute/extracted/run`.
