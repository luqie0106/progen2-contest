# MLP Native Decode-only — execution status

- Branch: `exp/mlp-native-decode-only`; source HEAD: `a66b748b6b58b5583ae332b365fa7617642e32e0`.
- Fixed hypothesis: native FP32 GEMM only in actual decode M=1/4/8; all prefill remains ATen.
- Baseline: qkv_fp32_optimized (not submission or joint-QK entry).
- Original evidence and failed plans are preserved unchanged.

| Phase | Status |
|---|---|
| Phase 0 | PASS |
| Phase 1 | BLOCKED |
| Phase 2 | NOT_RUN |
| Phase 3 | NOT_RUN |
| Phase 4 | NOT_RUN |
| Phase 5 | NOT_RUN |
| Phase 6 | NOT_RUN |

## Investigation and decision

Phase 1 BLOCKED: No module named 'torch'

- Prior evidence: fc_out 3648/3648 repeat checks non-bitwise; root cause remains unresolved.
- Native bias buffer is initialized before beta=1 GEMM; atomics are allowed. Neither fact proves safety or causality.
- This harness separates same-path first/previous errors from ATen/native cross-errors, stores every comparison and minimal anomaly inputs.
- Any same-path variation (including ATen) blocks automatic clearance. No allclose substitution for token or bitwise requirements.
- No memory/race sanitizer was executed. An observed PASS is not proof that all possible races are absent.
- Gate2: NOT_RUN. All 24 cases, including M=128/256/2048 prefill, remain mandatory.
- Candidate implementation, routing proof, full-token equality, ABBA speedups and profiler: NOT_RUN, pending Phase 1 clearance.
- No integration recommendation. No measured model speedup.
- Final classification: UNASSIGNED (blocked; none of the five measured outcomes is supported).

## Evidence

- This execution: `/Users/hualaiwu/Documents/progen2_contest/reports/mlp-native-decode-only/local-final`.
- Frozen configuration: `manifest.json`; source/environment identity: `identity.json`.
- Historical review: `reports/mlp-native-session-7css55by/REVIEW.md`.
- Original archive: `data/session-7css55by.all.tar.gz` (never overwritten).
