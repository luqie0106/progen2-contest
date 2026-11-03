# Joined GEMM+bias F, 27-layer screen

Status **PERFORMANCE_CANDIDATE**, following real gfx936 execution and independent
offline review. Full results and evidence boundaries are in `RESULT_20261103.md`.
Independent formal ABBA remains pending. Base is
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`. The opt-in candidate subclasses
`long_kv_attention.solution.Solution` and overrides only `_joined_projection`.
The existing ordinary F kernel is reused unchanged with `persistent=False`
(168 programs). The source feature branch is merged with its history intact.

The first DCU attempt, `20261103T100527Z-exp-joined-bias-f-27layer-836lxpxj`,
stopped during HIP runtime discovery before input sampling. No F numerical or
performance samples were collected. The checker now resolves capture symbols
through PyTorch's loaded module dependencies and records their actual library
using `dladdr`. The binding check runs before model compilation. Local shared
library stub checks cover vendor-style filenames and multiple loaded runtimes.
The subsequent `20261103T101613Z` run passed actual HIP capture and the frozen
numerical/performance gates.

Latest integration already includes capacity288 fused attention, long-KV Tile128,
and joined Inductor GEMM. It contains neither this ordinary F replacement nor a
new fc_out implementation. The effective-length capacity288 variant remains a
later experiment after this stage has a DCU result. The native fc_out still
initializes the output with bias and uses rocBLAS beta=1.

Historical F medians 88.240/86.240 us belong to the layer-0 B1/B8 session recorded
in `persistent_decode/RESULT_20261103.md`, execution `0aa8ddab4341219db9be5e98f9e2591ec87fa21f`.
Its recorded raw archive is `20261103T080152Z-exp-persistent-decode-kernel-evcd4bat.tar`,
SHA256 `c7e9f902692e41bbf30122d462870f590a0a1d0e89449582de70269fc0e73244`.
That archive was unavailable locally. Its raw samples have not been independently
recomputed here and are excluded from this experiment's comparisons.

Run `python -u joined_bias_f/run.py` on an exclusive gfx936. It first records
three consecutive real eager decode inputs for every layer, using the first
B1/B4/B8 public case and checking the four generated tokens. Each timing sample
replays 81 projections in three complete 27-layer sweeps. Twenty raw samples per
arm use fixed A/F/F/A order. Outputs, inputs, strides, HSACO and node types are
saved. Projection tensors must match exactly. All three F medians must be lower.
This conservative local equality and all-batch-positive policy is frozen before
hardware execution. No batch dispatch is introduced in this experiment.

The HIP capture graph is queried through the existing loaded runtime, using
`hipStreamGetCaptureInfo_v2`, `hipGraphGetNodes` and `hipGraphNodeGetType`.
No Profiler is run. The local graph must have 162 versus 81 kernel nodes,
without memcpy or embedded child graphs. QKV split/view/transpose must share
storage and the MLP output must remain contiguous. Full-model capture must then
show exactly 27 fewer kernel nodes with no added memcpy nodes.

Only LOCAL_PASS proceeds to the existing full Token/Graph/KV/five-request
lifecycle checks, then the unchanged Benchmark (3 warmups, 5 measured calls per
load). A0/F0 runs all four complete loads. Every load and the four-load sum must
improve before the small A1/F1/F2/A2 confirmation. Each mirrored pair must also
improve every load. A failed performance gate stops as NO_GAIN. An incomplete
or numerical/Graph failure stops as INCONCLUSIVE. No automatic retry or merge.
PERFORMANCE_CANDIDATE still requires independent formal ABBA before integration.

Caches, run identity, actual native binary and raw samples are retained below
`/public/home/xdzs2026_b0651/results/`. Runtime hashes are reused only when the
resolved file identity is unchanged. Every normal or exception exit prints
RESULT_DIRECTORY and EVIDENCE_TAR, with evidence permissions set to 777 before
packaging. Check that exact directory using
`python joined_bias_f/check.py <RESULT_DIRECTORY>`. This verifies stored raw
projection tensors, timings, tokens and graph summaries offline.

Local checks cover Python syntax, fixed policy decisions, mocked HIP node
enumeration, unchanged source inheritance and the existing tile ownership check.
The subsequent real DCU run passed HIP compilation, Graph execution, full Token
and diagnostic timings. These results do not establish an official contest score.

API signatures were checked against the
[ROCm 6.1 header](https://github.com/ROCm/HIP/blob/rocm-6.1.2/include/hip/hip_runtime_api.h).
