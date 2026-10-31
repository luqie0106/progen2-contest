# Stage 1 source review — 2026-10-31

**INCOMPLETE**: vendor source compatibility is reviewed; actual target runtime Q/K/V layouts and scale still need observation. No new FP32 Attention kernel, operator correctness test, or timing has run.

## Confirmed

Evidence: `data/fp32-flash-attention/20261031T152707Z-readonly-8g9h3pd_`. All 38 manifest files match their saved hashes and byte counts. All 18 successfully collected repository files match local source bytes. `benchmark.py` at repository root was absent; the actual local benchmark is `tools/benchmark_inference.py`. This missing optional file does not prevent review of the requested Attention sources.

Server Git HEAD and integration ref were `11e27f85bf3e64202c0e3772bf19571eae762a28`, branch `integration/fp32-optimized`. Local experiment base remains `8a0d526b5f7ce49a30736d05c841aee093e30c01`. Matching collected runtime bytes support this source comparison; they do not prove all uncollected files or installed native implementations match.

Collected metadata reports Python 3.10.16, Torch `2.4.1+das.opt2.dtk2504`, Triton `3.0.0+das.opt4.dtk2504`, FlashAttention `2.6.1+das.opt4.dtk2504`. Torch version source records HIP; gfx936/BW and memory capacity still need direct runtime confirmation. Package versions alone do not prove instruction support or performance.

### Requested compatibility questions

1. **Heads and dimension**: source config confirms H=16, E=1536, D=96, rotary width=48, maximum positions=1024.
2. **Shape/dtype/stride**: Attention core rejects non-FP32 Q/K/V, uses `[B,H,Q,D]`/`[B,H,K,D]`. Exact stride/contiguity is still inferred in `compatibility.md`, not runtime-confirmed. Prefill V remains a grouped-projection view; Q/K get fresh full-head RoPE allocations. Decode K/V are dynamically concatenated.
3. **Lengths**: public cases specify B1/L32/G256, B8/L32/G256, B4/L32/G512, B4/L512/G64. Source generation prefills once, then consumes one token each step. Inferred measured-call KV endpoints are 287, 287, 543, 575 respectively (last generated token is not fed back). Required microtests including K=544 remain useful; a later operator suite should also include 575 because the real L512 workload reaches it. B=4/G512 is not evidence for B8/G512.
4. **Mask**: square Q=K>1 uses causal SDPA; Q=1 uses no mask with all KV visible; chunked Q>1/K>Q uses explicit bottom-right causal slice. Do not substitute upper-left single-query causality.
5. **Scale**: Python float captured from `1.0 / float(module.scale_attn)`; FP32-rounded sqrt(D) upstream. Exact decimal/hex/default dtype is pending a runtime probe.
6. **Runtime constraints**: eval, dropout=0, no external/head mask or attention-weight output; baseline generation passes no such masks. No backward needed.
7. **Installed unequal lengths**: `flash_attn_triton.py` uses one `N_CTX=q.shape[2]` for Q/K/V addressing and loops. It is not a rectangular implementation. `flash_attn_triton_interface.py:isSameQKV` dispatches to it only for equal sequence lengths, integer-converted dropout=0 and head width in {16,32,64,128}; D=96 and unequal lengths fall back to `attn_torch_function.attention_neq`, which has not been collected/reviewed. No claim is made about that fallback's precision, masking or speed.
8. **Dot precision**: vendor `HIPOptions` lines 42–43 set default precision `ieee` and allowed list `('ieee',)`. `language/core.py:1507–1540` accepts explicit `input_precision="ieee"`; implicit mode can be affected by `TRITON_F32_DEFAULT`. Always specify IEEE at both new dot sites. This confirms API/source support, not a complete target kernel.
9. **Restrictions**: installed forward wrapper asserts D in {16,32,64,128} (`flash_attn_triton.py:570–580`). Forward addressing uses `qvk_offset=off_hz*stride_qh` for Q/K/V/output (`:128–165`), ignoring separate batch and per-tensor head strides. This fails our heterogeneous layouts. Block loads/stores lack boundary masks; current tuner includes BLOCK_M 64/128/256 and BLOCK_N 64/128. L=32 and nonmultiples cannot be certified safe. No FP32 wrapper rejection appears, and the two dot sites retain the operand dtype; this is not a demonstrated FP32 forward implementation on gfx936. HIP backend source selects wave size 64 for gfx9, accepts power-of-two warp counts, and gives dot lower shape bounds (16,16,8) for gfx9. These are compiler constraints, not proof of emitted matrix instructions.

### Reuse and rewrite boundaries

Reuse the online-softmax algorithm structure in vendor `flash_attn_triton.py:_attn_fwd_inner`, lines 29–83: running maximum, rescaling old sum/accumulator, adding the new probability mass, and final normalization. Preserve source provenance in the new independent prototype; do not vendor the whole installed package or change its files.

Rewrite Q/K/P/V loads, indexing and epilogue inside `experiments/fp32_flash_attention/`: independent B/H/sequence strides for each tensor and output; separate Q/K lengths; explicit Q/K/D boundary masking for D=96 padded to128; IEEE FP32 dot and FP32 softmax/output accumulation; no implicit FP16/BF16 conversion. Apply attention scale explicitly and validate rounding/order against Math SDPA. Keep single-query decode on a separate reduction path rather than forcing multirow dot padding. Do not reuse the installed autotuner, mirrored grid traversal, shared offset, backward or interface dispatcher.

## Inferred

Default vendor HIP dot should use IEEE when no conflicting environment override exists. Online-softmax reordering and approximate exp2 can still cause FP32 differences; no numerical bound or token equivalence follows from IEEE dot alone. Padding and stride-safe indexing require fresh implementation and testing.

## Unknown and next gate

At the captured instant there were no visible benchmark/profiler/python workers other than the collector, and HCU utilization/VRAM were 0%. `rocm-smi --showpids` returned code 0 **with errors** about inaccessible process information. It does not establish exclusive availability. A later probe must repeat resource checks and stop if ownership cannot be checked.

Server status lists 12 untracked paths, including user reports/scripts, historical archives, checkpoints and tuning CSV. They are preserved verbatim in `probes.json`; no cleanup, stash or server branch creation/switch is authorized by this report. Local worktree is clean before report changes; all new code remains on the existing experiment branch.

The next `probe_layout.py` observes a **single random-weight Attention instance** using the exact grouped/full-head/Math-SDPA installers. It does not load ProGen2 weights or integrate a new Attention implementation. It checks processes, utilization and open GPU device handles before importing Torch; unavailable/contended ownership stops the run. Its only compilation is the existing integrated RoPE kernel, with all temp/cache files isolated under this run's persistent directory. It records Q/K/V/output metadata, exact scale, device identity, and tokenizer lengths for B=1/4/8. It executes prefill32/512, immediately following decode33/513, and synthetic-cache decode K=32/64/128/256/512/544 (plus B4/K575). This is source-path layout evidence, not full-model inference validation or a timing measurement.

After this gate, freeze numerical criteria and deterministic/stress fixtures before running a minimal standalone kernel. Only passing operator correctness permits timing. No integration recommendation is justified yet.

## Local validation of the handoff

Python 3.10 syntax and shell syntax passed. Simulated preflight accepted an idle snapshot and rejected an extra benchmark process, nonzero device utilization and a device-ownership query error before Torch/Triton import. These are control-flow checks only. Actual HIP compilation, runtime probe completion, numerical correctness and performance remain untested locally.
