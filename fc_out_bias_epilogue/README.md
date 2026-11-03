# fc_out bias epilogue

Status **INCONCLUSIVE**, awaiting actual gfx936. Branch
`exp/fc-out-bias-epilogue` starts at latest integration
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`. The ordinary joined F and effective-length
Attention candidates remain separate. This control uses the current complete
long-KV integration.

The verified current fc_out path is native LinearPlan with routes
B1=10354, B4=8891, B8=9465. It initializes output from bias and calls rocBLAS with
beta=1. We choose scheme A, bias in the GEMM output epilogue. The candidate reuses
the existing Inductor max-autotune configuration on FP32 F.linear(x, weight, bias),
with TRITON GEMM backend and epilogue fusion enabled. Weight layout remains the
original contiguous [1536,6144]. One compiler path is screened. Compilation and
its existing autotuning finish before capture/timing. No custom persistent kernel
or parameter search is added. Only the fc_out expression of decode _joined_tail
changes for frozen public batches. Prefill follows the integrated model.

`python -u fc_out_bias_epilogue/run.py` records three consecutive real post-GELU
inputs at all 27 layers from short control generation for B1/B4/B8, checking
control Tokens. Each local sample replays 81 fc_out calls in three full layer
sweeps, rotating 1,019,215,872 bytes of real weights. Twenty samples per arm use
fixed A/B/B/A order. All raw inputs/outputs and post-replay outputs are retained.

The local gate requires finite FP32 outputs, rtol=1e-4/atol=1e-5, stable repeated
candidate outputs and Graph compatibility. One candidate GEMM kernel per call
must absorb bias initialization, with fewer kernel/memcpy/memset device nodes
than the control region. B1 bias initialization may be a memcpy node. HIP capture
nodes are queried through the actual loaded PyTorch dependency with the proven
runtime-binding fix. No Profiler runs.

A Batch is eligible when its rotated-region median decreases. Eligible public
batches are frozen in dispatch.json before full Token checks. At least one Batch
must improve. All local numerical/Graph cases must pass. A performance failure
stops as NO_GAIN. Missing numerical/fusion/Graph evidence stops as INCONCLUSIVE.
No retuning or automatic retry follows a failure.

LOCAL_PASS enters existing four-load full Token, Graph/KV and five-request
lifecycle checks. The full-step change in kernel/memcpy/memset counts must match
the local fused-bias region for each selected Batch. The unchanged Benchmark uses
3 warmups and 5 measured calls per load. Each modified load must improve,
unchanged loads must regress less than 1%, and the sum of four means must decrease.
Only a positive A0/B0 screen enters small A1/B1/B2/A2 confirmation, where both
mirrored modified-load pairs must improve. An integration decision requires
independent formal ABBA after a positive candidate.

The existing cache, node inspection and Token/Benchmark tooling is reused.
Every normal or exception exit writes logs, exit code, execution/source/native
identity, raw tensors and samples under the personal results root, sets 777
permissions and prints RESULT_DIRECTORY/EVIDENCE_TAR. Compiler binaries are
included and hashed. Use `python fc_out_bias_epilogue/check.py <RESULT_DIRECTORY>`
for offline numerical/timing checks. Failed children print their log tail.

Local validation covers syntax, public Batch dispatch, 27-layer input selection,
policy branches, worker entry and unchanged control sources. Actual Torch/HIP
compilation, fusion, full Token and device timing await DCU execution.
