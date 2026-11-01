> Current numerical status: **NUMERICAL_FAILURE**. The tested B1/L32 prefill compiled/executed on gfx936, but case10 failed the frozen elementwise criterion. Decode and the rest of the suite remain untested. See [NUMERICAL_FAILURE.md](NUMERICAL_FAILURE.md); earlier compatibility checkpoints follow unchanged.

> Latest stage: [STAGE1_COMPLETE.md](STAGE1_COMPLETE.md). Two target layout probes completed with identical31-record layouts; compatibility stage is complete. Standalone prototype and frozen185-case numerical handoff are prepared, but target prototype compilation/correctness/performance remain untested. Overall verdict INCOMPLETE.

> Update after server source return: see [STAGE1_REVIEW.md](STAGE1_REVIEW.md) and `source_review.json` for current findings. The initial source-collection checkpoint follows below. Runtime layout validation is still pending.

# FP32 FlashAttention compatibility — stage 1 pending

Status: **INCOMPLETE**. No target-device compilation, numerical test or timing has run.

## Confirmed (local source at base commit)

- Base: `8a0d526b5f7ce49a30736d05c841aee093e30c01`, current HEAD of `integration/fp32-optimized` when the clean workspace was checked. This is later than the supplied performance commit `11e27f8`; no new performance claim is attached to this base.
- Independent branch: `feat/fp32-flash-attention`; no extra worktree.
- `progen2/checkpoints/progen2-medium/config.json`: hidden size 1536, 16 heads, D=96, rotary width 48, max positions 1024, attention dropout 0.
- `qkv_fp32_optimized/core.py`: grouped Q/V/K split uses views; V bypasses RoPE. Q/K use `FullHeadTables.apply_full_head` and a fresh `[B,L,H,D]` allocation in `attention_rope_layout/kernel.py` before permutation.
- `attention_core/core.py`: FP32 only, eval only, no external/head mask, no attention-weight output. Dropout passed to SDPA is exactly 0.0. Native layout performs no external contiguous conversion.
- Square Q=K>1: `is_causal=True`, mask absent. Single query Q=1: `is_causal=False`, mask absent, all K/V visible. Chunked 1<Q<K: explicit bottom-right Boolean causal-buffer slice. A prototype can reject chunks initially; it must never silently apply upper-left causality to cached queries.
- Scale is a Python float captured as `1.0 / float(module.scale_attn)`. Upstream constructs `scale_attn` by taking a **FP32-rounded sqrt(D)**, then converting to the default dtype. Replacing this with a Python `1/math.sqrt(96)` is not source-equivalent. Actual captured value must be observed before operator comparison.
- `baseline/solution.py` generation prefills the encoded prefix then passes one token per decode with dynamic KV. Model generation uses inference mode and passes no masks.

## Inferred (requires target runtime observation)

For H=16, D=96, E=1536, assuming ordinary contiguous projection output:

| Tensor at SDPA | Shape | Expected element strides |
|---|---|---|
| Prefill Q/K | B,H,L,D | L*E,D,E,1 |
| Prefill V, projection view | B,H,L,D | L*3*E,D,3*E,1 |
| Decode Q | B,H,1,D | E,D,E,1 |
| Decode K/V after KV cat | B,H,T,D | H*T*D,T*D,D,1 |

Singleton dimensions affect contiguity flags. `torch.cat` output stride selection and actual allocations must be measured, not certified from these formulas. Projection-view V has a nonzero storage offset; Triton pointers already reference the first view element, so offsets must not be added twice.

## Unknown / stage gate

- Installed vendor FlashAttention Triton source, API, Q/KV length handling, masks, D/block/stride/architecture restrictions.
- Vendor default FP32 dot precision and both explicit IEEE dot sites in a complete forward; 32x32 dot success alone is insufficient.
- Actual running configuration, tokenizer-derived prefill lengths, Q/K/V strides/contiguity, exact scale/default dtype, Torch SDPA implementation and GPU resource availability.
- Installed source may differ from upstream. No upstream source is substituted for the vendor files.

## Proposed code scope after stage 1 closes

Only `experiments/fp32_flash_attention/`: reuse the reviewed vendor online-softmax recurrence; explicit FP32 IEEE QK and PV, FP32 normalization/accumulator, correctly masked D=128 padding, stride-based addressing without preparatory copies. Consider a separate single-query reduction kernel for decode, avoiding padded multi-query dot work. No backward, dtype conversion, autotuning or integration patch.

Numerical acceptance criteria and deterministic/stress fixtures must be frozen in the next stage before the first target kernel run. Correctness must gate timing. All requested shapes and per-element/shape error metrics remain pending; no pass is inferred from this source review.
