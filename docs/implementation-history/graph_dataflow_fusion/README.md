# Graph dataflow candidate A — READY_FOR_DCU

Base: origin/integration/fp32-optimized at
`3321e466a48562fc950f95c0ad7b91ebb06f97cc` (fetched 2026-11-02).
Control entry: `cross_module_gemm/solution.py`.
Candidate entry: `graph_dataflow_fusion/solution.py`.

A is implemented: extend the existing joint RoPE launch with direct K cache stores
and V copy in its K region. Q reuses the existing `_rotary_kernel` body. K retains
the same sign-bit flip, two separately rounded FP32 multiplies and add, with the
same compiler flags. No attention arithmetic, mask, cache capacity, residual order,
GEMM concatenation/slices, prefill, native MLP, or benchmark rules change.

Per layer per decode step, source-level removal is one full-head K temporary,
one K index_copy_ and one V index_copy_. The former K write/read pair is removed;
V still reads the original joined projection once and writes its cache once.
Thus 54 independent cache-copy launches per 27-layer step are removed in source.
The combined kernel does more work; actual launches and speedup are not measured.
This is direct cache integration, not a repeat of full-head output layout tuning,
FlashAttention, or joint-QK RoPE alone.

B: inspected but skipped as a separate implementation. Joined projection slicing,
split, view and singleton-sequence transpose are views; GEMM slicing and layout
stay intact. No separate pre-attention contiguous/copy was found beyond A's cache
writes. C: deferred until A's real-device result, not implemented and not ruled
out. No double-Add experiment is repeated.

The candidate compiles its four public kernel shape specializations during
construction. No autotuning/search is used. Original control Graph warmup/capture
lifecycle is inherited. Device tests must confirm capture/replay and timing; local
syntax/structural checks do not constitute a Triton compilation or numerical pass.

## One server run

Reserve an exclusive BW DCU window. From the existing server repository, check
status and fetch before creating a separate worktree. Do not overwrite a dirty
checkout. Model assets must exist under that worktree's `progen2/`; link the
existing server assets explicitly if they are not tracked. Use the same accepted
native extension cache/DTK environment as the integration validation.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
base=/public/home/xdzs2026_b0651/results
work="$base/graph-dataflow-work-$(date +%Y%m%dT%H%M%S)"
git worktree add --detach "$work" origin/feat/graph-dataflow-fusion
cd "$work"
git status
git rev-parse HEAD
ls -lh graph_dataflow_fusion/solution.py tools/run_graph_dataflow.py
# If assets are absent, link the existing server asset directory (no overwrite).
if [ ! -e progen2 ]; then ln -s /root/progen2-contest/progen2 progen2; fi
ls -lh progen2/tokenizer.json progen2/checkpoints/progen2-medium/config.json
out="$base/graph-dataflow-$(date +%Y%m%dT%H%M%S)"
python tools/check_graph_dataflow.py && python tools/run_graph_dataflow.py --out "$out"
# Read this exact run; do not search for older results.
cat "$out/review.json"
ls -lh "$out.tar.gz"
```

The launcher saves environment, executing SHA, relevant source hashes, native
library/extension identity, per-request Graph diagnostics, output strings, original
Benchmark samples, logs and exit codes; its finally block archives partial results
on a normal Python exception. An OS kill cannot guarantee archive creation.

Gate order: random strided joined-QKV inputs, all-cache bit checks including
untouched slots at boundary positions, eager/Graph replay with changing device
positions, real joined-projection input bit checks in every layer for four loads,
four full public Token/Graph requests, alternate inputs and repeat requests without
caller reset. Gate failure stops timing. Scope is local Q/K/V bit equality plus
full output Token equality; not full-model bitwise equality.

Screen uses original full generate(), warmup=1/repeat=2/all four loads. Promotion:
any load reduction >=2% and no load regression >=1%. No sample filtering/retry.
Positive screen automatically runs independent-process A1/B1/B2/A2 with original
Benchmark warmup=3/repeat=5. Existing formal rule is preserved: every load >=1%
reduction, both mirrored pairs faster, and max(B)<min(A). Checks/log writes occur
outside Benchmark's timing interval.

FORMAL_ABBA_PASS is not PREMERGE_VALIDATION_PASS: return this archive to the
implementation chat so it can fetch latest integration, create an independent
`exp/graph-dataflow-premerge` branch, perform a true merge, then validate the
combination before pushing. No integration/main merge is authorized. If A fails,
retain its evidence and continue to C from this implementation chat.

## Current evidence

Local macOS/arm64 only: `tools/check_graph_dataflow.py`, Python syntax compilation
and `git diff --check` passed. BW gfx936 / Torch 2.4.1 / HIP 6.1.25065 compilation,
actual four-load Token/Graph, complete generation timings, formal ABBA and premerge
are all NOT_RUN. Decision: READY_FOR_DCU, no speedup claim.
