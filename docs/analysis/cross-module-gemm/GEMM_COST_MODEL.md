# Phase 1 — structural cost model

27 blocks; D=1536, I=6144, H=16, head width=96, FP32.
M=B*L for prefill; M=B for one decode step. N,K follow row-major Linear.
FLOPs count multiply and add as two operations; biases/nonlinear work excluded.

| Linear | GEMM (M,N,K) | FLOPs | Weight MiB |
|---|---|---:|---:|
| QKV | (M,4608,1536) | 14,155,776 M | 27 |
| out_proj | (M,1536,1536) | 4,718,592 M | 9 |
| fc_in | (M,6144,1536) | 18,874,368 M | 36 |
| fc_out | (M,1536,6144) | 18,874,368 M | 36 |

Four projection GEMMs/block (108/model pass), plus two Attention batched
matrix products/block. SDPA implementation may emit more than two device kernels;
GEMM/API counts are not kernel counts. LM head adds one (M,32,1536) Linear outside
blocks; original prefill computes logits for the full sequence. One generated
sequence request has one prefill plus G-1 decode steps.

Per block projections: 56,623,104*M FLOPs and 108 MiB logical weight payload.
QKV + fc_in: 33,030,144*M FLOPs, 63 MiB weights, exactly the same after merging.
The remaining projections: 45 MiB. Biases add 30 KiB/block, unchanged.
All blocks' projection weights total 2916 MiB (logical one read each, not measured
HBM traffic; cache/reloads and algorithm workspaces can change physical reads).

| Workload | Prefill M | Decode M | Projection GFLOPs/block prefill | Decode |
|---|---:|---:|---:|---:|
| B1/L32/G256 | 32 | 1 | 1.811939328 | 0.056623104 |
| B8/L32/G256 | 256 | 8 | 14.495514624 | 0.452984832 |
| B4/L512/G64 | 2048 | 4 | 115.964116992 | 0.226492416 |

Attention FLOPs/block: approximately 4*B*L*S*D (full dense causal prefill uses
S=L, not triangular FLOP savings); decode uses 4*B*C*D because this Graph
attends fixed capacity C=L+G with an explicit mask. Softmax/scaling excluded.
The capacity is not simply the currently visible token length.

## Candidate A upper bound and costs

Decode-only prototype: 4->3 projection GEMMs/block, 108->81 per Graph step;
including the head 109->82. Two batched Attention products/block remain.
For G256: 6885 fewer logical GEMM calls/request; G64: 1701. Prefill unchanged.
No FLOPs reduction. No compulsory weight-read reduction. Repeated input reads
can save at most one logical 4*M*D payload/block: B1 6 KiB, B8 48 KiB,
versus 63 MiB projection weights. Cache behavior can make even that saving zero.
Graph replay remains G-1 launches: removing a GEMM node does not remove a replay.
Possible savings are device node scheduling and better GEMM shape/weight/input
reuse; host dispatch during warmed replay is already largely amortized.

Joined weight (10752,1536) adds 63 MiB/block = 1701 MiB across 27 blocks while
original parameters/plans are retained. Setup must read/write those rows once;
measure setup wall time and peak memory. Original state_dict/weights remain intact.
Joined output has stride 10752 versus separate strides 4608 and 6144. QKV/MLP
slices are views; fc_in bias add materializes contiguous MLP input to unchanged
GELU/native fc_out. The QKV head views are valid, but downstream RoPE/index_copy
may have different memory access costs. QKV holds the joined allocation alive
through Attention. Allocation lifetime/Graph pool growth can exceed logical
output payload. No unconditional contiguous copy is added to QKV.

Current Graph GPU GEMM execution fraction is UNAVAILABLE: existing historical
launch/API profiles are not a measured current-Graph device breakdown. CPU API
wall times and device cumulative duration cannot substitute for it. If f is the
true current target-GEMM wall-time fraction and g its fractional improvement,
ideal end-to-end reduction <= f*g before extra costs (Amdahl), not 25% simply
because projection calls drop by one quarter. With no elimination of arithmetic
or weights, the theoretical unlimited-GEMM bound f is deliberately not predicted.

Decision: enough structural novelty (one fewer large projection/block) for ONE
minimal decode prototype, but no predicted percentage gain. No kernel search,
no prefill rewrite, no new profiler framework, no ABBA until an end-to-end signal.
