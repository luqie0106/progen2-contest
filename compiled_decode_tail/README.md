# Compiled decode tail: local gate

Base: `origin/integration/fp32-optimized@3321e466a48562fc950f95c0ad7b91ebb06f97cc`, entry `cross_module_gemm/solution.py`. This branch currently contains a probe only, not a model implementation.

## Selected boundary

Each block computes `(attention_out + mlp_out) + h`, then the next block applies `ln_1`. Probe those two adds plus the next LayerNorm, returning both the updated residual and normalized output; only 26 internal boundaries are counted. The first LN and final LN remain outside. QKV/fc_in share the joined GEMM; fc_in bias is a separate add before the existing custom GELU, whose kernel implements the GELU formula only. Joint RoPE covers Q/K rotary arithmetic; fc_out is the existing native LinearPlan (including bias initialization). Math SDPA, cache writes and attention output projection remain unchanged. No actual kernel count is inferred from source.

The earlier double-add kernel is a different scope but already had an inconclusive ABBA, so it is not retested by itself. Earlier full-step compile explicitly disabled joint RoPE and custom GELU for launcher compatibility, creating graph breaks; the report's roughly 81 breaks is an estimate, not an independently measured count (`git show 1fb856a`).

## Frozen local gate

Run only on an otherwise idle BW DCU. `run.sh` records environment, source hashes, trace, generated Inductor code and seven alternating device-event samples, each covering 100 replays, for B1/B4/B8. Inputs are synthetic FP32 with model configuration's width and epsilon; the test does not claim real layer input coverage. The test changes an input after capture to verify fresh replay. The standalone trace is collected outside timing and is not a full-model profiler.

Before integration, all three cases must pass eager and replay `allclose(rtol=1e-5, atol=1e-5)`, compile with `fullgraph=True`, and show actual kernel fusion with no extra layout conversion in trace/generated code. Every batch must save at least 0.5 µs and 10% in median measured replay time; otherwise stop at `NO_GAIN` (numerical failures are `NUMERICAL_FAILURE`). If trace is missing device events, kernel counts are unavailable, not zero evidence. Check generated code for intermediate allocation: the residual output is necessarily retained for the next block; any other intermediate must be documented. Device-event replay timings can include launch gaps; they are a local screen, not an isolated kernel duration or a full-generation result. The estimated savings are 26 × measured difference per decode step, not a forecast of end-to-end performance; multiply by actual decode steps as appropriate.

Passing the local gate only permits implementing the boundary inside the existing full-step graph. It does not authorize a performance claim. Then run full public Token validation and a four-load generation screen against the exact integration control. Freeze the latter's thresholds before running: every load must have 100% Token match and valid Graph/state; at least one load must improve by 2% or more and none regress by 1% or more, using paired same-session means. Stop before formal ABBA if any gate fails. Do not integrate into `integration` without separate user confirmation.

## Fused attention quick survey

`NO_READY_CANDIDATE`: [Triton 3.0 fused attention tutorial](https://github.com/triton-lang/triton/blob/v3.0.0/python/tutorials/06-fused-attention.py) is a full-sequence FlashAttention example, with its example test in FP16, not a ready FP32 Q=1, head 96, static-KV implementation. Current [AITER unified attention](https://github.com/ROCm/aiter/blob/main/aiter/ops/triton/attention/unified_attention.py) includes decode and effective-length handling but expects a paged cache/block table; its current code and gfx936 / HIP 6.1 / Triton 3.0 / FP32 combination have not been established. Adapting it would require compatibility and layout work, so no claim that it cannot work; no kernel has been tested here. No new FlashAttention implementation or split-KV experiment was started.

## Local gate result: 20261103T010625Z-uicLG5

BW/gfx936, execution SHA `61acf772fe18a6942ffed63dfc7bdb252e944f97`; Torch 2.4.1/HIP 6.1.25065/Triton 3.0.0. Exit 0. Synthetic local `allclose` and changed-input standalone Graph replay passed for all three batches. Maximum LayerNorm absolute differences B1/B4/B8 were 1.19e-7 / 2.38e-7 / 9.54e-7; residuals matched bitwise on these inputs. Trace contained 3 eager device kernels vs 1 compiled Triton kernel in every case. Output code shows two output buffers and one fused add/LayerNorm kernel, with no layout copy. `fullgraph=True` compiled the local function; this does not prove the complete model graph.

| Batch | Eager replay median µs | Compiled replay median µs | Reduction |
|---|---:|---:|---:|
| 1 | 35.992 | 29.058 | 19.27% |
| 4 | 40.494 | 36.360 | 10.21% |
| 8 | 34.616 | 29.526 | 14.70% |

These replay timings include possible host submission gaps. The single separately collected trace lists eager device durations 13.60/10.88/11.04 µs vs compiled 4.48/4.64/4.64 µs; these are single profiler observations, not robust latency samples. Local gate passed; actual full-model performance remains unknown. Evidence tar SHA-256: `c90c6be2fb17807ae72a3413bce6702d535b3a2e731383514d5810a40e3b21fc`; the local tar remains under `results/` and is not part of the commit.

`solution.py` now supplies the opt-in candidate: the original step is transformed at three audited expressions; first LayerNorm and the final residual remain unchanged. Warmup triggers compilation before the unchanged Graph capture. `run_screen.sh` runs full four-load public Token and lifecycle gates for control and candidate, followed by one control/candidate four-load screen with 3 warmups and 5 measured repetitions each. The existing worker checks Graph state progression and tokens. All stages are serial, and failure stops the session. A successful screen is not ABBA or official scoring; user confirmation is still required before an integration merge.

## Screen startup failure and adapter fix

`20261103T011114Z-screen-eNUebx` ran SHA `7aa5f083f547c0855748fd00cd8a403da11cf7ee` and stopped in `tokens-A` during installed-model identity collection, before any Token generation or timing. The reused worker assumed its A entry was a pre-Graph solution and therefore passed full-Graph metadata (`kv_cache_optimization=true`) to a legacy observer expecting the installed pre-Graph combination's metadata. For both entries, this experiment now uses the same installed-combination metadata accessor already used by the worker for its Graph side; actual full solution metadata is still recorded separately. The observer's checks and inference path are unchanged. No local-gate threshold or frozen screen criterion changed. Failed archive SHA-256: `8024f2bd3af89bee9f43120a04c00dafff7f45523b716497f1997fbf378c481c`.
