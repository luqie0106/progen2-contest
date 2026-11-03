# Graph replay granularity review

Decision: **NO_GAIN** for the proposed A3a single-token replay aggregation. This is a structural conclusion, not a measured claim that host replay overhead or device idle is negligible. No candidate was implemented or benchmarked.

## Identity and scope

Base: `origin/integration/fp32-optimized@73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`, verified against `git ls-remote` on 2026-11-03. The entry `submission/solution.py` selects `long_kv_attention.solution.Solution`. Its chain through `attention_cap288`, `joined_inductor_dataflow_tail`, `graph_dataflow_compiled_tail`, `graph_dataflow_fusion`, and `cross_module_gemm` inherits `generate` and `_capture` from `full_step_graph.solution.Solution`. Capacity dispatch changes `_step` and attention, not replay granularity.

## Current structure

- `full_step_graph/solution.py:_capture` captures one invocation of the dynamically dispatched `_step`. The current dataflow step loops over all 27 blocks, then computes logits, greedy allowed-token selection and device state updates. The compiled-tail and attention rewrites retain that outer loop. One replay therefore covers the whole decode step, not one layer.
- `generate` runs prefill and selects the first token, then calls `self._graph.replay()` exactly `count - 1` times. Thus each subsequent decode token has one Python replay call; the first generated token has none. A one-token request needs no replay. This is a source-level call count, not a current HIP API trace.
- The replay loop contains no explicit synchronize or per-token host copy. Capture explicitly synchronizes before and after capture; a new shape may capture in `generate`, so a first uncached request must not be assumed capture-free. The final `.cpu().tolist()` waits for output. Backend-internal synchronization cannot be ruled out by source inspection.
- Prefill copies each layer's K and V into static caches once per request. Inside each captured step, `self._input.copy_(token)` remains once and `_tokens.index_copy_` records output; there is no host-issued input copy per layer per replay. The visibility `index_fill_` remains per step; request initialization also has `fill_` calls. Source alone does not identify all generated device fill kernels or their cost.
- Dataflow fusion writes RoPE K/V directly to static cache instead of the earlier per-layer `index_copy_` calls. Joined projection combines QKV and fc_in input projection. Compiled tail combines residual/next-layer normalization in its stated region. Capacity 288 and long-KV routes change attention; none removes the whole-step replay or all state updates.

## Timing evidence and decision

No matched trace or per-call Host API time, device graph execution time, device idle gaps, or end-to-end token latency was found for this exact current execution path. They are unknown and must not be inferred from call count. The older `reports/full-step-graph/20261101-231834/audit.json` explicitly describes Python replay and device progression evidence rather than an HIP Graph API trace; it is corroboration of the earlier whole-step design, not a current timing measurement. `reports/fp32-current-evidence` reports zero graph launches in its old trace and does not establish timing for this entry.

There is already one graph spanning all layers and no intervening host input copy, so the requested within-token graph-region aggregation has no identified remaining merge boundary. A short measurement cannot create such a boundary; do not implement A3a or run the conditional Token, lifecycle, four-load screen, or ABBA. NO_GAIN does not prove absence of a different host or device bottleneck and is not a performance measurement.

## A3b feasibility only

Greedy selection after prefill is device-side inside `_step`; `_input`, static KV, `_position`, `_counter`, visibility and output token storage are updated on device. The current host loop issues one replay per remaining fixed token count; output conversion is on host only after the loop. There is no data-dependent early-stop condition in this path: termination is the host-specified fixed `max_new_tokens`. A multi-token graph would need to preserve fixed-count handling, safe cache bounds, request lifecycle and capture/dispatch behavior, and demonstrate a genuinely avoidable host gap. The latter is not measured. No sampler, stopping logic or control-path redesign is proposed, and no cross-token graph was implemented.

No new DCU execution, numeric validation, performance screen or official score is claimed. Integration and main were not modified.
