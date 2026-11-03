# BW Phase 1 — 2026-11-03 10:42:03

Decision: **POSITIVE_CANDIDATE (local only)**. User supplied terminal output of server run `jgi-review-20261103T104203`, execution commit `0d5c1c7761b43804984dd66ba651569811a8f42b`. Parsed final JSON is archived as bw-phase1-result.json, including raw samples; generated output-code and autotune extracts are archived separately. Original server run.log/debug/cache remain on server. We did not independently connect to the server or verify GPU exclusivity.

| M | baseline graph us | candidate graph us | saved us | reduction |
|---|---:|---:|---:|---:|
| 1 | 105.600 | 83.520 | 22.080 | 20.909% |
| 4 | 108.800 | 87.200 | 21.600 | 19.853% |
| 8 | 109.920 | 88.160 | 21.760 | 19.796% |

All three: capture OK, replay comparison true, local max abs/rel error 0, no NaN/Inf, output FP32 [M,1,10752], stride [10752,10752,1]. Local result covers one real layer-0 input per M only.

Actual profiler name `triton_`; generated wrapper symbol `triton_tem_fused_mm_0`. Autotune top choices M1 `triton_mm_10` 60.3us (tie mm_11), M4 `triton_mm_35` 60.6us, M8 `triton_mm_58` 61.4us. These autotune names/times differ from graph call timings. Source selected metadata: BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, GROUP_M=8; matrix_instr_nonkdim 0/16/0 for M1/4/8. FP32 accumulation, ALLOW_TF32=False, B_PROLOGUE_CAST_TYPE=None. Wrapper allocates FP32 output and calls one Triton kernel, with reshape/reinterpret metadata; no extern GEMM or layout conversion kernel in selected wrappers. Profiler also reports one Triton launch. Baseline GSU1 names are retained in JSON (M8 uses MT64x32x16).

Requested supported options max_autotune=True, triton.cudagraphs=False, force_same_precision=True. Compilation 4.488/13.535/13.621 seconds before timing. Eager candidate median 117.44/117.92/119.52us vs baseline 104.64/105.04/106.56us: eager is slower; useful positive signal is outer graph replay.

Simple 27*(G-1)*saved_us estimate: Load1 152.021ms, Load2 149.818ms, Load3 298.015ms, Load4 36.742ms. These are theoretical sums, NOT generation measurements. Load3 selected for next screen because it has most decode steps; per-layer hot-weight behavior can differ materially in the full model.

Next command (same worktree with checkpoint links):

```bash
git fetch origin codex/joined-gemm-inductor-review
git checkout --detach origin/codex/joined-gemm-inductor-review
python tools/run_joined_inductor_generation.py --out /public/home/xdzs2026_b0651/results/jgi-generation-$(date +%Y%m%dT%H%M%S)
```

This first runs four full official token cases, observing candidate capture routes (108 joined/tail calls per capture including three warmups). Only after passing does it start independent A1/B1/A2/B2 processes using the unchanged existing benchmark: Load3, three warmups and three repeats each. Frozen rule is both pair medians faster AND pooled median >=1% improvement with exact outputs. Failure stops before formal ABBA; no auto merge. The runner and draft integration have syntax validation only locally; no full-token/full-generation success claimed yet.
