# Graph elementwise candidate: decode-attention-merge-view — READY_FOR_DCU

Base: frozen `exp/graph-dataflow-premerge` at
`aa391b66ee79db241e5aca3e4d20dd5df660fed0` (integration ancestor `3321e466`).
Control entry: `graph_dataflow_fusion/solution.py`.
Candidate entry: `graph_elementwise_fusion/solution.py`.

## Change

The inherited decode step ends each attention block with

```python
out = out.transpose(1, 2).contiguous().view(batch, 1, self.width)
```

The math-SDPA output is `[B, heads, 1, head_width]` and contiguous. The
`transpose(1, 2)` swaps the heads axis with the size-1 sequence axis, and
`.contiguous()` therefore materializes an **identity copy** (the flat order
`b*1536 + h*96 + w` is unchanged). The candidate replaces the whole expression
with a single bit-identical no-copy view:

```python
out = out.reshape(batch, 1, self.width)
```

Removes 27 redundant per-layer copy launches per decode step. No rounding, no
layout semantics, and no Token change. If the SDPA output were ever
non-contiguous, `reshape` still returns the correct tensor (it would copy, never
mismatch), so correctness does not depend on the contiguous-output assumption.

Not repeated here (already implemented/decided by other branches): residual
+LayerNorm fusion, double residual Add, joined-bias+GELU, joint RoPE/direct KV
(`graph_dataflow_fusion`), and isolated decode attention kernels.

## One server run

Reserve an exclusive BW DCU window. From the server repository, do not overwrite
a dirty checkout; link model assets if absent.

```bash
cd /root/progen2-contest
git status && git branch --show-current && git fetch origin
base=/public/home/xdzs2026_b0651/results
work="$base/graph-elementwise-work-$(date +%Y%m%dT%H%M%S)"
git worktree add --detach "$work" origin/feat/graph-elementwise-fusion
cd "$work"
git rev-parse HEAD
if [ ! -e progen2 ]; then ln -s /root/progen2-contest/progen2 progen2; fi
bash tools/run_graph_elementwise_server.sh
```

The launcher symlinks the model assets, reuses the frozen native extension
(from `TORCH_EXTENSIONS_DIR` when exported, otherwise a deterministic rebuild of
`mlp_native/native.cpp`), runs the local check, then the gate → four-load screen →
positive-only ABBA, and archives the evidence as `<out>.tar`.
