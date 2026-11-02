# Acceptance policy v2 — explicit user revision

2026-11-01. Supersedes the **acceptance decision**, not original v1 data or manifests.
Original run `73a2bc5`, session `3lOwJuRH`, remains BLOCKED under v1.

## Protocol review

Repository competition materials `docs/SUBMISSION.md` specify generated-character consistency, not intermediate tensor bitwise identity. Its scoring text allows lower consistency for some points; this experiment deliberately retains the stricter **100%** requirement. `public_test.py` compares all returned amino-acid positions against public FP32 references; its exit code alone does **not** enforce 100%. The v2 worker explicitly enforces it.

`baseline/solution.py` uses FP32, greedy argmax restricted to 20 amino acids, dynamic KV and exactly G steps. It is unchanged. Candidate inherits qkv_fp32_optimized generation unchanged. V2 runs the actual baseline as well as current control and candidate and saves full token IDs, strings and per-step logits. No intermediate allclose replaces complete token equality.

The bundled official PDF is not independently text-extracted in this local environment; this review is based on the shipped executable protocol and submission rules. Any additional official stricter requirement overrides v2.

## Numerical change

- Keep rtol=1e-4, atol=1e-5, finite FP32 checks unchanged.
- Record same-path bitwise differences and errors, but do not automatically reject finite in-tolerance differences.
- Existing 18,720 comparisons may be reassessed without rerunning the 48-input investigation.
- Existing evidence does not establish uninitialized memory, illegal access or a race. This is **not proof of their absence**, nor a claim native is safe because ATen fluctuates. Atomics remain allowed and root cause remains unknown.
- Complete generated tokens must match both actual FP32 baseline and public references; additionally require equality to current qkv control.

## New ordering and unchanged performance thresholds

1. Reassess Phase 1; candidate operator/components and all 24 MLP numerical/routing cases.
2. Full four-load generation on baseline, control and candidate. Stop on first mismatching workload, save logits and first differing position.
3. Independent 24-case MLP Gate2: same 8-block/16-repeat ABBA, `paired.stable_positive` for changed decode, <=1% mean regression for unchanged prefill. No cases removed.
4. Formal unprofiled model ABBA: existing benchmark unchanged, warmup=3, repeat=5, eight ABBA blocks. Every load stable_positive and geometric speedup >1.

All prefill uses original nn.Linear. Runtime phase is supplied by actual ProGenBlock `layer_past`; unknown context falls back. Native only supports FP32 contiguous [B,1,K] on device, M=1/4/8 and fixed indices. Unsupported native runtime errors are not swallowed. Every Linear call increments a per-layer/role/phase/M/path counter. Benchmark counters are exported on process exit, not written inside measured calls.

Default switch `PROGEN_MLP_NATIVE_DECODE_ONLY=0`; v2 worker explicitly enables it. QKV, attention, GELU, RoPE and cache implementations unchanged.

## Limitations

Full logits capture deliberately synchronizes diagnostic token runs; these are not performance measurements. Intermediate capture still covers original first two steps/three layers, not every later activation. Sanitizers have not run. Statistical claims require hardware outputs; local mock tests validate only routing logic and configuration.
