# Current experiment verdict: NUMERICAL_FAILURE

The first target correctness run stopped at case10: B1/H16/Q32/K32/D96, unmasked, large_logits. Nine cases passed, one failed the frozen per-element bound, and175 were not run. The failing output at [0,10,14,16] differs by7.742643356323242e-5 against an allowed7.662992477416992e-5. RMS/finite/layout/input/bitwise-repeat checks passed, but they do not override the elementwise failure. No timing or model integration was performed.

See [NUMERICAL_FAILURE.md](NUMERICAL_FAILURE.md) for the complete current report, and `numerical_failure_review.json`/`review_numerical_failure.py` for independent saved-tensor verification and explicitly limited FP64 diagnostics. Prototype and thresholds remain unchanged at source commit ded495f. The cause is not conclusively isolated; testing, tuning and performance work stop at this numerical gate. All earlier artifacts and reports are retained.

## Historical checkpoints retained below

> Latest stage: [STAGE1_COMPLETE.md](STAGE1_COMPLETE.md). Two target layout probes completed with identical31-record layouts; compatibility stage is complete. Standalone prototype and frozen185-case numerical handoff are prepared, but target prototype compilation/correctness/performance remain untested. Overall verdict INCOMPLETE.

> Latest: [LAYOUT_ATTEMPT_1.md](LAYOUT_ATTEMPT_1.md). The first layout run stopped before Torch import on an unnecessary kfd/fuser prerequisite. The corrected probe uses standard-library proc-fd inspection; no target layouts or new-kernel results are available yet.

> Update after server source return: see [STAGE1_REVIEW.md](STAGE1_REVIEW.md) and `source_review.json` for current findings. The initial source-collection checkpoint follows below. Runtime layout validation is still pending.

# FP32 FlashAttention research

**INCOMPLETE** — local source review and read-only server collector prepared. Target installed source, actual runtime layout, compilation, correctness and performance evidence are absent. This is not a finding that FP32 FlashAttention is correct, slow, fast or unsupported.

## Confirmed

User has browser-only access to the DCU server. No SSH endpoint is available to this chat. Local workspace was clean, and `feat/fp32-flash-attention` was created directly from `integration/fp32-optimized` at `8a0d526b5f7ce49a30736d05c841aee093e30c01`. No worktree, push, merge, installed-package change, integration change, benchmark or profiler change was made.

See `compatibility.md` for local source findings. D=96/H=16 and single-query all-KV-visible semantics are confirmed from local sources. Exact target scale and strides still require observation.

## Read-only collection

`collect_readonly.py` uses only Python standard library. It copies relevant installed FlashAttention/Triton/Torch sources and repository sources, records package metadata without importing frameworks, captures Git identity/status, process listing and read-only `rocm-smi` queries, hashes files, and creates a uniquely named compressed evidence bundle below the existing persistent repository `data/fp32-flash-attention/` tree. Missing tools/files are retained as evidence rather than silently replaced. No model weights, broad environment dump, private keys or dependency installation is collected.

The collector creates only its own evidence files. It performs no GPU computation, compilation, model loading or cache initialization; it does not certify an idle device. Process candidates and GPU process queries require review before later experiments. The current server branch is only recorded, never switched. A dirty server workspace is preserved and must be addressed explicitly before later branch creation/execution.

## Inferred

The full-head RoPE allocation and grouped value view imply distinct prefill layouts; dynamic KV concatenation likely produces a different decode K/V layout. These expected formulas are not runtime observations.

## Unknown / next step

Return the collection archive. Review installed forward implementations and restrictions first. Only after that review should a small runtime layout/scale probe run during a confirmed idle interval, followed by the minimum standalone kernel and staged operator tests. No new kernel was written before this gate, as requested.

Operator validation, online-softmax stability, finite outputs, raw errors and all per-shape timings are **not run**. No model integration recommendation is supported. Full generation consistency and four-workload ABBA would remain separate future work even if operator tests pass.

## Local validation

Python syntax and CLI behavior are checked locally; the persistent-directory guard rejects non-server paths. These checks do not exercise ROCm/DCU or installed vendor packages. Git commit identity is available from the containing experiment-branch commit; the collector records the exact deployed HEAD and copies/hash-checks its own source in each archive.
