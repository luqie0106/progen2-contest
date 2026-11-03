# Compiled Prefill experiment

Status: ENVIRONMENT_BLOCKED (no BW session configured locally). No measured performance claim.

Run from repository root on BW:

    python tools/run_compiled_prefill.py

Boundary: each of 27 prefill MLPs, fc_in -> activation -> fc_out -> dropout. Only B4/L512; fullgraph=True, dynamic=False, Inductor defaults supported by Torch 2.4.1. Decode uses inherited native bindings, never these compiled callables. No weights or official benchmark changed.

Frozen screening: exact full tokens, local assert_close rtol/atol 1e-5, >=5% prefill gain and >=2% host end-to-end median gain. Positive screening requires subsequent four-load token verification and official ABBA before acceptance; runner does not implement that promotion stage yet.

Events bracket input creation, model forward, KV copy/first-token setup, and replay. Event span excludes reset/allocation, includes host submission gaps. Host timer includes reset, tokenization and output transfer. These metrics must not be added together. Capture is warmed before measurement and measured capture raises. Prefill fraction uses device span only. Output records baseline and compiled medians separately. Timing is diagnostic and adds event overhead.

Compilation occurs during validation/warmup. Compare timing_compile_stats fields for new graphs; any change invalidates timing. Cache reuse across processes, layout conversions and launch counts remain to be verified on BW. No profiler is started. Compile failure propagates rather than falling back. This is an executable experimental candidate, not an accepted optimization.
