# Small-M GEMM backend: initial evidence

Status: **PENDING_DCU**, not NO_GAIN or POSITIVE_CANDIDATE. Base is
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`; `submission/solution.py` uses
`long_kv_attention.solution.Solution`. No computational code was changed.

- Joined projection: the integrated class inherits the compiled joined linear.
  Prior real-input BW evidence for M=1/4/8 identified generated
  `triton_tem_fused_mm_0`, FP32 accumulation, TF32 disabled, with outer Graph
  capture/replay passing. It was a prior execution, not proof of the backend
  selected in a new environment. See `docs/analysis/joined-gemm-inductor/BW_PHASE1.md`.
- Decode fc_out: `mlp_native_decode_only/core.py` fixes rocBLAS solution indices
  10354/8891/9465 for M=1/4/8. `mlp_native/native.cpp` calls FP32
  `rocblas_gemm_ex` with the selected index and beta=1, after initializing the
  output from bias. The source identifies the library and solution index, not
  the actual device kernel symbol. Prior integrated Graph tests passed with this
  path. A second wrapper around the same plan would not be an independent backend.
- Attention out_proj: `full_step_graph/solution.py` calls the model's
  `out_proj`; the available source does not establish the selected device kernel.
- Historical BW inventory `reports/full-step-graph/20261101-231834/raw/C2/environment-before.json`
  records gfx936, FP32 highest, TF32 off, rocBLAS 4.1 and hipBLASLt 0.6
  libraries and relevant symbols. hipBLASLt was inventory only: target FP32
  shape support, algorithm availability, actual kernel, and capture/replay are
  unproven. Library presence is not evidence that a candidate works. Current
  runtime versions and loaded library identities require fresh verification.

No new device benchmark, numerical comparison, Token check or model screen was
run. Do not proceed to A4 or full-model screening until an independent candidate
is demonstrated on an exclusively scheduled DCU and passes the requested local
threshold. Do not classify an untested hipBLASLt path as NO_GAIN. No formal ABBA
or integration merge is authorized by this task.
