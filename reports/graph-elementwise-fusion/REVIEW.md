# Decode-attention-merge-view: NO_GAIN

Real DCU session: `graph-elementwise-20261103T093825`.
Execution SHA: `184763870389c3ef711019ade62eac199c3b9a3d`.
Control: `graph_dataflow_fusion`; candidate: `graph_elementwise_fusion`.
No inference source changed after this session. No integration/main merge.

## Numerical / Graph

Real gfx936, Torch 2.4.1, HIP 6.1.25065, FP32 highest, TF32 disabled.
Gate exited 0: four public full-generation loads produced 4608/4608 tokens
plus request isolation, Graph progression and finite logits all passing.
The candidate replaces `transpose(1,2).contiguous().view` with a bit-identical
`reshape`, so full Token equality is expected and confirmed.

## Real four-load screen

Unmodified full generate Benchmark, warmup=1/repeat=2, no Profiler.
Positive reduction means candidate faster.

| Load | Reduction |
| --- | ---: |
| load1 B1/L32/G256 | -0.249% |
| load2 B8/L32/G256 | -0.067% |
| load3 B4/L32/G512 | +1.940% |
| load4 B4/L512/G64 | +3.031% |

Screen rule (any load >=2%; no load <=-1%) was met (load4 >=2%, load1 > -1%),
so the positive-only formal ABBA ran.

## Formal ABBA — NO_GAIN

warmup=3/repeat=5, A1/B1/B2/A2, original frozen rule (every load >=1%;
both mirrored pairs positive; max(B)<min(A)).

| Load | Reduction | passed |
| --- | ---: | :--: |
| load1 B1/L32/G256 | -1.277% | false |
| load2 B8/L32/G256 | +0.658% | false |
| load3 B4/L32/G512 | -0.220% | false |
| load4 B4/L512/G64 | -0.533% | false |

Decision: **NO_GAIN**. The screen's load3/load4 gains were 2-sample noise; the
5-sample ABBA shows no real speedup (load1 even regresses ~1.28%, within the
shared-DCU state noise). The 27 per-step identity copy kernels removed by the
candidate are effectively free inside the captured Graph, so eliminating them
contributes no end-to-end time.

## Evidence preservation

Server archive:
`/public/home/xdzs2026_b0651/results/graph-elementwise-20261103T093825.tar`
(2.9M). Raw Benchmark JSON, gate/requests.json, per-leg result.json, logs,
exit codes, environment/runtime/identity records and review.json are inside.
No further DCU command is required for this rejected candidate.
