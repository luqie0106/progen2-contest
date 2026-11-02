# Phase 0 — actual dependency audit

Date: 2026-11-02. Base: `e594d9d84a5ae4e79c0eb0bb8d5f8021b462778f`.
Remote confirmed using GitHub commit API and subsequently successful SSH fetch.
Isolated branch: `feat/cross-module-gemm`. Source hashes: BASE_IDENTITY.json.

## Current control and acceptance boundary

Current integration entry is full_step_graph/solution.py, not submission/solution.py.
The real ancestry includes grouped QKV, joint QK RoPE, expanded device RoPE tables,
custom GELU, native block dispatch, static KV and full-step decode Graph.
reports/full-step-integration/MERGE_DECISION.md records MERGE_ACCEPT and two
premerge sessions; post-merge regression is WAIVED_BY_USER / NOT_RUN, not PASS.
This is the accepted integration source control, with that explicit validation gap.
No double-add revival or no_joint control is introduced. Their non-promotion is
taken from the current task instruction; no new ablation evidence is claimed here.

## Block graph (not a sequential two-LayerNorm Transformer)

```mermaid
flowchart TD
 H[Block input h / residual] --> LN[One ln_1: x]
 LN --> Q[Grouped QKV Linear: q,v,k]
 Q --> R[Existing joint RoPE + KV]
 R --> A[Math SDPA]
 A --> O[Attention out_proj + dropout]
 LN --> I[MLP fc_in + bias]
 I --> G[Existing custom GELU]
 G --> F[MLP fc_out + bias + dropout]
 O --> ADD1[Add 1: attention + MLP]
 F --> ADD1
 ADD1 --> ADD2[Add 2: previous sum + h]
 H --> ADD2
 ADD2 --> NEXT[Next Block]
```

There is NO residual add between Attention and fc_in, NO ln_2, and NO post-LN
inside the block. The two adds implement `(attention + mlp) + residual`; their
FP32 order must be retained. Final model ln_f is outside all blocks.

## Q1 — input identity, not shape equality

Upstream ProGenBlock.forward assigns `hidden_states = self.ln_1(hidden_states)`
and passes that same variable to self.attn and self.mlp. Neither path mutates it.
Installed grouped Attention projects that argument directly. MLP block dispatch
only substitutes the MLP callable; both prefill and decode use the same LN output.
More importantly, full_step_graph.Solution._step directly calls:
`x = block.ln_1(h)`; `qkv = block.attn.qkv_proj(x)`;
`h = out + block._mlp_decode(x) + h`. The closure immediately calls fc_in(x).
Thus these are the same Python tensor object, FP32, device and contiguous layout;
fc_in has no data dependency on Attention output or the residual sum.
Actual-input observer checks in the hardware gate must verify pointers/strides.
QKV has no bias; fc_in has a 6144-element FP32 bias. out_proj has no bias;
fc_out has a 1536-element bias. Native fc_in initializes output with bias and uses
rocBLAS beta=1; moving bias to a separate post-GEMM add is mathematically valid
but is NOT a promise of identical FP32 rounding.

## Q2 — other Linear opportunities

Q/K/V already use ONE 1536->4608 Linear; grouping only permutes its rows to
[q|v|k]. Repeating that optimization is rejected. Attention out_proj consumes
Attention output; fc_out consumes GELU(fc_in(x)); neither shares x. Algebraically
combining those output projections would concatenate different inputs and add
bias/residual reassociation, with no weight/FLOP reduction and a new reduction
order. GELU prevents collapsing fc_in/fc_out. There is no duplicate Linear.
Across blocks x_next depends on the entire previous block plus LayerNorm, so
weights cannot precompute activations across blocks. Load-time concatenation
of existing projection rows is legal; multiplying weights across LN/GELU/SDPA is not.

## Q3 — supplied v4 dataflow

external_v4/solution.py is the repository's unchanged supplied solution_v4.py
(SHA256 b9671cf65030d6833f477ebad0862fb6a5a27b82dc1503c7605af5831e884117).
The specific .bak file is not present; no byte identity with an unseen .bak is claimed.
Both its _forward_step and _graph_decode_step compute ln_1(h), joint bias-free
Linear, split QKV and fc_in output, add fc_in bias, then parallel Attention/MLP,
finally `out + hidden + h`. This shared-input idea applies mathematically.
Its raw interleaved mp_num=8 QKV decoding, separate RoPE and manual Attention
are different from our grouped QKV/joint RoPE/math-SDPA/native MLP control.
Do not import those execution paths or infer this candidate's performance from v4.

Phase 0 conclusion: candidate A is mathematically legal. FP32 numerical and Token
acceptance remain untested; mathematical equivalence is not bitwise equivalence.
