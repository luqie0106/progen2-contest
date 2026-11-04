# Single-layer branch-overlap probe: implementation boundary

This is a single-layer diagnostic implemented in `overlap.py`, not measured
evidence or a full-model candidate. The runner selects it with `--mode overlap`.
Use the current integration and the same public trajectories as the decode
diagnostic. Joined projection already produces both QKV and MLP input. The
experiment begins after that operation, and compares the same actual operators:

1. Attention branch: RoPE/direct KV write, effective-length or long-KV
   Attention, output layout conversion and out projection.
2. MLP branch: existing GELU/fc_out path, including split-K4.
3. Join: the existing residual/next-LayerNorm computation, keeping its original
   operation and floating-point order. Neither branch may read stale data.

Capture true inputs for layer 13 at early, middle and late positions of each
load, with the original shapes, strides, valid KV and position. Capture is
outside measurement and must not alter the original request state. Record the
actual allocation/weight footprint: a single hot-layer result alone does not
represent 27 rotating layers.

Construct two graphs using identical sampled tensors and operators. The control
uses the current sequential order. The candidate forks only after Joined is
ready, runs the two independent branches on separate streams, and joins both
before the existing residual. Explicit events express every dependency and
both branches must rejoin the capture stream. Do not assume another stream is
automatically captured or that an output allocator is stream-safe. Fail directly
if target HIP/PyTorch graph capture rejects the sequence.

Before timing, compare both branch outputs and final output, confirm finite
FP32 values, verify unchanged input/KV boundaries and repeatability. Reset any
mutated KV to the same state before each replay. Time the whole graph, including
fork/join costs, using the same warmup and all raw samples for both orders;
record the device and runtime identity and use no automatic retry or sample
selection. The observation establishes feasibility only: overlapping kernels
may compete for the same resources, and single-layer device timing cannot be
converted directly into a complete-generation gain.

If the probe shows a reproducible opportunity, independently implement a full
model candidate, preserving dependency and residual order. It then needs new
full Token, Graph/KV, request lifecycle and four-load unprofiled performance
checks against the then-current integration. No overlap result is claimed yet.
