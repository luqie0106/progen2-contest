# Persistent joined projection experiment

Status: **INCONCLUSIVE / UNTESTED on DCU**. Base integration is
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`; branch is
`exp/persistent-decode-kernel`. Control is `long_kv_attention.solution.Solution`,
the actual default submission at that base. No existing computation files changed.

## Evidence and scope

Current joined projection calls compiled FP32 linear, then slices QKV and adds
MLP bias in a separate eager operation. Residual/next LayerNorm, RoPE/KV stores
and attention are already fused; they are not credited as new opportunities.
The historical joined GEMM phase-1 record in
`docs/analysis/joined-gemm-inductor/BW_PHASE1.md` reports graph-region medians
83.52/88.16 us for M1/M8. These are old hot-weight local measurements, not current
full-model GEMM fractions, device gaps, or an estimate of removable time.
Current host submission, attention/MLP fractions, HBM traffic and replay
dependency cost remain unavailable. The probe samples only the identified region.

The implementation uses 16x64x64 FP32 tiles, IEEE dot input precision, FP32
accumulators and stores, and no split-K. 80 Triton programs each process tile
IDs `pid, pid+80, ... <168`, completing 2 or 3 logical GEMM-plus-bias tasks in
one kernel lifetime. There is no persistent guarantee of one block per CU;
hardware placement is not controlled. Each program owns disjoint output
columns and completes the entire K reduction. No atomic flags, spin waits,
cross-block barrier or cooperative launch is used. Correctness does not depend
on all 80 programs being resident simultaneously. Actual VGPR/spills/LDS are
recorded if the vendor compiler exposes them; occupancy is not inferred.

Scheduling follows the basic static tile-loop concept in the
[Triton persistent matmul tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/09-persistent-matmul.py).
No NVIDIA TMA, low precision examples or new-version-only scheduling APIs are used.

Three fixed arms: A=current compiled linear+bias, F=same custom kernel with 168
single-tile programs (ordinary fusion), P=80 persistent workers. F isolates the
fusion effect from persistence. Both custom paths write contiguous QKV and MLP
buffers, so output layout differs from A's QKV slice; full-path validation must
include this change. No claim that persistence eliminates additional kernel
boundaries compared with F: both should have one launch. Compared with A, one
bias node and the MLP intermediate write/read are structurally removed;
expected logical traffic reduction is `2*M*6144*4` bytes, not measured HBM bytes.
Weight traffic is not eliminated. A custom GEMM may lose more than fusion saves.

Maximum speedup is `T_current/(T_current-T_eliminable)`. Both the current
whole-model eliminable time and this bound are **unknown**, saved as null;
observed trace gaps alone do not prove eliminability. Host Graph replay counts
are unchanged and are never credited as eliminated launches. Full Megakernel
development is stopped pending positive local and complete-generation evidence.

## Local probe and frozen decision

Run `python persistent_decode/launch.py` on an exclusive gfx936. It obtains the
first actual layer-0 decode input for B1/B8 using two-token current-control
generation, checks those control tokens, and saves real input/weight/bias tensors.
Each arm compiles and warms before timing, then captures the entire region.
Twenty single-replay device samples per arm use fixed mirrored A/F/P/P/F/A order.
CPU submission time is Python-visible replay-call duration, not pure driver
launch cost. Profiling is separate: one replay per arm, raw Trace retained.
Kernel-category activity intervals produce count, union and observed gaps;
missing activity is unavailable. GEMM and bias cannot be separated inside the
fused kernel. HBM and synchronization counters are not collected or guessed.
Layer-0 hot-weight locality is a limitation, not full-model performance evidence.

P must beat both A and F median device time by >=1% on both batches, with exact
local tensor equality and observed traces. This intentionally conservative local
screen may reject FP32 reorderings; no tolerance-based promotion is permitted.
Numerical difference or missing trace gives INCONCLUSIVE and stops promotion.
Measured failure of the timing rule gives NO_GAIN. LOCAL_PASS is only permission
to proceed to full Token/Graph validation, not PERFORMANCE_CANDIDATE.

The opt-in `persistent_decode/solution.py` changes only `_joined_projection`.
It is provided for the next gate, **not enabled in submission**. After local pass,
check all 4 public full Token outputs, existing Graph/KV progression, capture
dispatch and five-request lifecycle before timing complete generation with the
unchanged `tools/benchmark_inference.py`. Start B1/B8, proceed to B4 and long KV
only if positive. No complete-generation success has been recorded. No retries,
sample selection, automatic integration or full-Megakernel expansion.

The launcher puts caches and artifacts under the personal results directory,
uses existing permission helpers, then packages logs, exit code, identity,
samples, traces and compiled artifacts as a .tar on successful/failed process
exit. Abrupt kill/power failure cannot be packaged by a Python finally block.
Rebuilt native binaries are not claimed identical to older accepted artifacts.

## Offline verification

Use the exact RESULT_DIRECTORY printed by this run:
`python persistent_decode/check.py /public/home/xdzs2026_b0651/results/<this-run>`.
This recomputes medians, decisions and trace summaries. It does not certify
hardware execution or complete Token correctness. Return this run's EVIDENCE_TAR.

Local validation: Python syntax, tile partition/store coverage, synthetic trace
interval aggregation and diff whitespace checks. No local HIP/Triton compile,
DCU timing, full Token, resource occupancy or end-to-end claim.
