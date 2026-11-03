# FP32 decode attention local screen

This is an isolated experiment based on integration `3321e46`; no model path is replaced. Run only on an otherwise idle BW DCU, from this checkout with the normal model assets and Python environment:

```sh
python -u fused_decode_attention/screen.py 2>&1 | tee fused-decode-screen.log
```

The script captures layer-0 tensors from real eager execution of the integration decode body at the first and last decode step. It checks five batch/capacity combinations, math-SDPA output, mask boundaries and nonfinite examples, and graph replay after changing Q and the mask. It warms and compiles before capture and alternates GPU-event samples of captured graphs. It stops on the first correctness or median latency regression. Output samples are microseconds per replay. Check GPU occupancy and coordinate with other experiments before running. Graph timings and local numerical tolerance are screening evidence only, not complete-model performance or token acceptance.

The candidate uses one CTA per batch/head, pads D=96 to 128 and the capacity to a power of two, then performs parallel FP32 reductions for QK, max, softmax sum, and PV. It reads the complete fixed-capacity KV and device boolean visibility mask. It launches one Triton kernel and creates no global intermediate tensor other than its output. SDPA kernel-launch and intermediate counts are not measured by this script; obtain those separately with the site's ROCm profiling tool before promotion.

The reduction tree differs from PyTorch's math SDPA; Triton `exp` and SDPA's exponential implementation may differ, and FP32 contraction is disabled for this kernel. Math SDPA may split the scale between Q and K while this candidate scales the dot product. On the target PyTorch 2.4.1 HIP backend the fully masked row produces NaNs; the candidate follows that observed behavior, which may differ on other PyTorch versions. The script explicitly tests representative NaN/Inf and mask cases, but a pass is not a proof for all exceptional inputs. If compilation, graph capture, an edge case, or the full token gate fails, do not integrate or benchmark full generation. After a positive local screen, integration and all 4,608 token comparisons remain mandatory; full-generation screening and a pre-frozen ABBA rule follow only after tokens pass.
