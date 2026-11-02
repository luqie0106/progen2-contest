# Joined projection slice → bias/GELU: NOT_TESTED

Independent branch: `feat/graph-cross-module-dataflow`.
Created from fetched `origin/integration/fp32-optimized` at
`3321e466a48562fc950f95c0ad7b91ebb06f97cc`, then fast-forward merged the existing
`exp/graph-dataflow-premerge@aa391b66ee79db241e5aca3e4d20dd5df660fed0` ancestry.
The existing true integration/feature merge `b47bd3a` is retained; no feature was
copied or cherry-picked. Integration, main and teammate branches are untouched.
Historical measurement SHA `ceef0bc3da79cf440129612a297a276400dd06f9` is not asserted
to be the current execution SHA. The new run records its actual HEAD.

Control: **graph_dataflow_fusion/solution.py**, not the older integration entry.
Candidate: **graph_cross_module_dataflow/solution.py**.

## One remaining dataflow operation, one candidate

Actual `cross_module_gemm/core.py:project` runs a single unchanged `F.linear`,
then returns QKV as a view and materializes `joined[..., 3*width:] + bias`.
`_joined_tail` subsequently reads that continuous FP32 temporary in Custom GELU.
The joined allocation has shape `[B,1,7W]`; its MLP slice `[B,1,4W]` has batch
stride `7W`, so simply flattening the raw slice would read QKV columns for B>1.

The candidate returns that raw slice as a view. Its GELU reads the correct strided
rows, adds bias with an FP32 instruction, and evaluates exactly the existing
Custom GELU expression with `enable_fp_fusion=False`. The output is a fresh,
contiguous `[B,1,4W]` allocation consumed by the same native fc_out plan.
No new reduction, GEMM implementation, GEMM size or dispatch route is introduced.

Source-level expectation: remove one bias-add launch and one `4*B*W`-element
biased temporary per layer, hence 27 launches per step. Remove the temporary's
write/read traffic (27 * 2 * 4*B*W * 4 bytes per step); the joined GEMM output,
bias reads, GELU output and native fc_out remain. These are static expectations,
not measured kernel counts or a performance claim.

Difference from existing Graph Dataflow Fusion: that candidate fused RoPE with
K/V cache stores. This candidate leaves it completely unchanged and fuses the
remaining joined-projection bias materialization into its existing GELU consumer.
It does not repeat grouped QKV, shared-input GEMM, RoPE, static KV/position state,
residual/LayerNorm, double Add or standalone Mul/Add attribution experiments.
Existing residual association `(attention + mlp) + h` remains unchanged; the local
integration record says double Add was not promoted. No residual fusion is added.

Boundary inspection was limited to the actual step: QKV splits and head views
are metadata operations. Direct RoPE-KV already removes the separate K temporary
and K/V cache-copy operations. Attention's singleton sequence transpose does not
by itself prove a device copy; the remaining `contiguous()` depends on the actual
SDPA output layout, so no new layout candidate or copy-removal claim is made here.
MLP output and residual behavior are unchanged. No second candidate is bundled.

## Graph buffer lifetime

No writes target the joined storage or bias. QKV and raw MLP are read-only views
of one GEMM allocation; the raw MLP view remains live through the GELU call.
The candidate creates its own GELU output and never aliases K/V, residual, native
fc_out output, logits or device counters. It inherits allocation, warmup, capture,
reset and replay unchanged, using Graph's existing private allocation pool.
There is no new persistent buffer or cross-step state. DCU replay gates still
must prove these source-level expectations under the real runtime.

## Frozen acceptance and actual status

1. Real gfx936 / Torch 2.4.1 / HIP 6.1.25065, FP32 highest, TF32 disabled,
   TunableOp disabled. Explicitly reuse the accepted native artifact below;
   record actual extension and BLAS library SHA identities in each process.
2. Random joined-stride B1/B4/B8: eager and captured GELU bitwise equality with
   `fused_gelu(raw + bias)`, source immutability and changed-input replay checks.
3. Actual joined-GEMM inputs at all 27 layers for the four public workloads:
   108 bitwise comparisons, then uninstrumented four-load full Token/Graph gate
   (4608/4608 tokens required), alternate-input/repeat request isolation.
   The unchanged RoPE/kernel history is reused, not re-audited.
4. Unmodified Benchmark, all four loads: B1/L32/G256, B8/L32/G256,
   B4/L32/G512, B4/L512/G64. Screen warmup=1/repeat=2; any load >=2% reduction
   and no load regression >=1%. Negative stops immediately; no automatic retry.
5. Positive screen automatically continues to independent-process A1/B1/B2/A2,
   warmup=3/repeat=5. Each load >=1% reduction, both mirrored pairs positive,
   max(B)<min(A). Preserve all raw samples. No integration merge is authorized.

Local checks passed: GELU expression/stride/lifecycle contracts, unchanged
RoPE-KV structural check, Python syntax, CLI entry loading, diff whitespace, and
an injected worker exit=42 verifying stop/archive behavior and tar member 777
permissions. These are CPU checks only, not Triton compilation or simulated DCU
acceptance. **Full Token: NOT_RUN. Real DCU screen: NOT_RUN. ABBA: NOT_RUN.**
Decision: **NOT_TESTED**.

The shared existing worker only gains optional entry/source/setup arguments and
failure details; its default entries and Benchmark rules remain unchanged.

## Server commands

Use an exclusive DCU window with the same accepted DTK environment. This creates
a new checkout and outputs under results, without switching the server's current
branch or overwriting files. The binary path/hash comes from the accepted
cross-module GEMM premerge record in `docs/analysis/cross-module-gemm/CANDIDATE_DESIGN.md`.
A missing/different artifact stops the run; it does not trigger JIT rebuilding.
The server script links only absent weight files, pins the documented binary,
runs the current output directory through the offline checker, and prints its archive.

```bash
(
set -eu
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
base=/public/home/xdzs2026_b0651/results
mkdir -p "$base"
chmod 777 "$base"
work="$base/graph-cross-module-work-$(date +%Y%m%dT%H%M%S)"
git worktree add --detach "$work" origin/feat/graph-cross-module-dataflow
chmod 777 "$work"
cd "$work"
git status
git rev-parse HEAD
ls -lh graph_cross_module_dataflow/solution.py tools/run_graph_cross_module.py tools/check_graph_cross_module.py
bash tools/run_graph_cross_module_server.sh
)
```

The launcher saves process logs/exit codes, actual execution/source/runtime
identity, local bit gates, complete output strings, Graph diagnostics and all
Benchmark samples. Success, negative screening and ordinary Python exceptions
all archive the exact current directory as `.tar`, with permissions set before
packaging and archive mode 777. Symlink targets (weights/shared caches) are never
chmodded. SIGKILL/machine loss cannot guarantee a final archive.

## 2026-11-02 real DCU outcome: NO_GAIN

Session `graph-cross-module-20261102T224614`, execution `356bc09717993db7caa431f9233818f990256326`:
9 random and 108 actual-input bitwise checks, all 4608 public tokens, Graph and
request-isolation checks passed. Screen reductions by load were -0.429591%,
+1.589972%, +1.200769%, -1.392931%. The frozen screen failed; no ABBA/retry/merge.
The earlier NOT_TESTED sections document the pre-run state only. Current decision
is **NO_GAIN**. See [raw evidence and review](../reports/graph-cross-module-dataflow/REVIEW.md).
