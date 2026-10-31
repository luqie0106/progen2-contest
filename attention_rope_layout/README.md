# Attention RoPE output assembly candidate

Base: integration/fp32-optimized, 40c8d8c. Entry: attention_rope_layout.

Accepted into `integration/fp32-optimized` after the full-load ABBA run
`repeat.qmV3Vn` at `de13eef`. This is now the integration entry; the old
`rope_fp32_fused_mlp` entry remains the control. See
[integration evidence](../docs/analysis/attention-rope-layout-qmV3Vn/REPORT.md)
for the full archived data and measurement boundaries.

Only the partial-RoPE result assembly changes: the existing FP32 arithmetic
writes a full head, copying unrotated lanes directly. Output stays contiguous
[B,S,H,D], followed by the original permute. Dynamic KV cat, ExpandedRopeTables,
Math SDPA, GELU and precision settings retain the integrated implementation.
The original entry remains the A control in this feature checkout.

The installer transforms only the partial-RoPE block of the upstream forward
AST at construction, before SDPA wrapping. This avoids duplicating or rewriting
the full Attention forward. It checks the expected block structure and fails
if it changes. No per-token AST work and no global function mutation occur.
The no-partial-rotation branch continues using the original fused implementation.

short.MAyMLL: both B1/B8 have 810 cat calls: 432 RoPE assembly and 378 dynamic KV.
The aggregate cat times cannot be split by call count. Removing 432 calls does
not establish a speedup. The new kernel covers more lanes and must be measured.

## Validation

Local: `python tools/check_attention_rope_layout.py` executes the actual kernel
AST on CPU, checking bit patterns and strides over 41 cases and 16 Attention
forwards (prefill, decode, cached chunk). This is NOT HIP execution or full-model
Token validation. The existing integrated constructor tests also remain relevant.

On the synchronized feature branch at /root/progen2-contest:

```bash
cd /root/progen2-contest
git status
git branch --show-current
# Only after this local feature is committed and pushed:
git fetch origin codex/attention-rope-layout
git switch codex/attention-rope-layout
git pull --ff-only origin codex/attention-rope-layout
git log -1 --oneline
ls -lh tools/run_attention_rope_layout.sh tools/check_attention_rope_layout.py
bash tools/run_attention_rope_layout.sh
```

No reset/stash/force. Do not run fetch/switch instructions before the feature
exists remotely. The local work is not automatically committed or pushed.
The runner saves HIP bitwise checks plus compiler arithmetic artifacts, full
four-load precision capture against the integrated control, and profiler-free
ABBA (3 warmup/5 repeat). Return the exact printed result directory archive.
A successful process exit alone is insufficient: inspect full generated Token
agreement, reports and all benchmark consistency fields, then compare both
paired directions and process drift. Keep all slow samples. No performance
claim or acceptance until actual HIP and full generation checks pass.
