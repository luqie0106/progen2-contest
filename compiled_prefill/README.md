# Compiled Prefill experiment

Status: ENVIRONMENT_BLOCKED (no BW session configured locally). No measured performance claim.

Run from repository root on BW:

    python tools/run_compiled_prefill.py

Boundary: the fc_in and fc_out linear operations in each of 27 prefill MLPs; existing activation and dropout execute outside the compiled callable. Only B4/L512; fullgraph=True and dynamic=False. Decode uses inherited native bindings, never these compiled callables. No weights or official benchmark changed.

Frozen screening: exact full tokens, local assert_close rtol/atol 1e-5, >=5% prefill gain and >=2% host end-to-end median gain. Positive screening requires subsequent four-load token verification and official ABBA before acceptance; runner does not implement that promotion stage yet.

Events bracket input creation, model forward, KV copy/first-token setup, and replay. Event span excludes reset/allocation, includes host submission gaps. Host timer includes reset, tokenization and output transfer. These metrics must not be added together. Capture is warmed before measurement and measured capture raises. Prefill fraction uses device span only. Output records baseline and compiled medians separately. Timing is diagnostic and adds event overhead.

Compilation occurs during validation/warmup. Compare timing_compile_stats fields for new graphs; any change invalidates timing. Cache reuse across processes, layout conversions and launch counts remain to be verified on BW. No profiler is started. Compile failure propagates rather than falling back. This is an executable experimental candidate, not an accepted optimization.

Update: the previous full-MLP compilation captured the existing custom Triton GELU and failed because its enable_fp_fusion launch option reached an incompatible Inductor launcher. The experiment now compiles the two FP32 linear operations using one shared fixed-shape callable, leaving the original custom GELU eager. This narrower boundary can only be judged by measurement; kernel launches and layout changes have not been verified. A change in Dynamo stats after warmup invalidates screening. Run baseline and candidate together with python tools/run_compiled_prefill.py.
