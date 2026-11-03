# Final result: POSITIVE_CANDIDATE

Four-load formal ABBA PASS, using user-supplied BW result from execution of `5e4b4c3093a7eb6e83cb208b549035d0df2ef34d`. No merge performed. Runtime source remains unchanged after this measured commit; subsequent commits archive evidence only.

## Full-generation evidence

A = cross_module_gemm control; B = joined_gemm_inductor. Four independent processes A1/B1/B2/A2, every process runs all four official loads with 3 warmups and 5 timed repetitions. 80 measured requests in total. Pooled medians below combine the two processes for each side (10 samples each). They are elapsed full generation times, not local kernel extrapolations.

| Official load | A median s | B median s | Saved ms | Time reduction |
|---|---:|---:|---:|---:|
| B1 L32 G256 | 1.815176 | 1.580052 | 235.124 | 12.953% |
| B8 L32 G256 | 2.308790 | 2.136137 | 172.654 | 7.478% |
| B4 L32 G512 | 4.369991 | 4.112090 | 257.901 | 5.902% |
| B4 L512 G64 | 0.651053 | 0.605044 | 46.009 | 7.067% |

Independently recomputed all medians, paired-process comparisons, sample counts, finite positive times and complete A/B separation from pasted raw samples. All four pass frozen >=1% reduction, both paired medians lower, max(B)<min(A). The two copies of JSON in pasted text match exactly. See bw-formal-abba-result.json and bw-formal-abba-recomputed.json.

## Numerical / Graph / kernel chain

- Local real-input M1/M4/M8 screen: max absolute and relative error 0, finite outputs; HIP Graph capture/replay all pass. FP32 output [M,1,10752], stride [10752,10752,1]. Local graph-call savings 22.080/21.600/21.760 us.
- Selected generated symbol `triton_tem_fused_mm_0`, profiler name `triton_`. Autotune leading choices mm_10 (M1 tied with mm_11), mm_35 (M4), mm_58 (M8). Generated wrappers show one Triton GEMM call, no ATen/rocBLAS/hipBLASLt call or conversion kernel. ALLOW_TF32=False, FP32 accumulation, no B prologue cast. See bw-generated-code-extract.log.
- Four official full Token cases passed before performance screening according to successful gated runner result; the runner also checks candidate joined route counts and Graph device progression.
- Load3 two-process-pair full-generation screen passed with 5.562% pooled median reduction, both pairs positive. See BW_GENERATION_SCREEN.md.
- Formal runner only returns PASS after every measured request has exact reference tokens and all four loads complete; its observer checks finite final logits and stable Graph/KV through repeated requests. Supplied result reports PASS. Server diagnostics/benchmark JSON were not provided in this message, so their contents have not independently been audited locally.

## Scope and reproducibility

Only joined projection dispatch is replaced. Full-step Graph, static KV, Attention/RoPE, other GEMMs, official benchmark and weights are unchanged. Compilation/autotune occurs during construction or warmup before formal timing. Keep original server result directories, including tokens.json, diagnostics.json, source.json, policy.json and per-process benchmark result.json/run.log, as primary artifacts. Archived final summary is user-provided evidence, not a claim of direct local BW access. No independent confirmation of exclusive device occupancy or second formal session is made.

Reproduce from server checkout with existing checkpoint files:

```bash
cd /public/home/xdzs2026_b0651/results/jgi-review-work.s4KOuF
git fetch origin codex/joined-gemm-inductor-review
git checkout --detach origin/codex/joined-gemm-inductor-review
python tools/run_joined_inductor_abba.py --screen /public/home/xdzs2026_b0651/results/jgi-generation-20261103T105013 --out /public/home/xdzs2026_b0651/results/jgi-formal-repeat-$(date +%Y%m%dT%H%M%S)
```

This is optional reproduction, not a request for another run. Experiment is complete with positive candidate result; merging/promoting into integration is a separate action.
