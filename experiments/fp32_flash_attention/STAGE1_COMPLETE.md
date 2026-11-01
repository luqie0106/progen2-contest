# Stage 1 complete — 2026-11-01

Overall experiment verdict: **INCOMPLETE**. Compatibility/source/layout stage is complete; the new Attention prototype has not been compiled, run or timed on the target.

## Confirmed

Both explicitly reviewed runs completed:

- `20261101T011650Z-layout-h11w39iw`, archive SHA256 `a031d34b4d65b9881e7f3c1cfd799131edf05ed85e3b2163cc3dfe9066211983`.
- `20261101T011708Z-layout-21nnptjh`, archive SHA256 `3a81edb119aac7a05ba647ecb2973c7c19c112ae0e73eefc2cc7a9d18181310b`.

Archived files match extracted evidence; returned probe source matches the committed probe; all 13 checked runtime source files match. Both runs have the same 31 layout records and finite existing Math-SDPA outputs. Resource snapshots have no visible compute competitors, no ownership blockers or read errors, and 0% device utilization. These are visible-namespace snapshots, not exclusive host reservations. Server HEAD and 12 untracked paths remain unchanged and preserved. `review_layout_evidence.py --repo <repo>` reproduces these offline checks; `layout_review.json` records their result.

Observed target: BW, gfx936:sramecc+:xnack-, 80 multiprocessors, property-reported65520MB memory, HIP6.1.25065, Torch runtime version2.4.1 (package metadata reported vendor suffix earlier). H=16, D=96, default/input/output dtype FP32, dropout0. Exact scale: Python float `0.10206206890174671`, hex `0x1.a20bd60185886p-4`; upstream sqrt tensor value `9.797959327697754`.

| Path/tensor | Shape | Element stride | Offset |
|---|---|---|---|
| Prefill Q/K | B,16,L,96 | L*1536,96,1536,1 | 0 |
| Prefill V | B,16,L,96 | L*4608,96,4608,1 | 1536 |
| Prefill output | B,16,L,96 | L*1536,L*96,96,1 | 0 |
| Decode Q | B,16,1,96 | 1536,96,1536,1 | 0 |
| Decode K/V | B,16,T,96 | 16*T*96,T*96,96,1 | 0 |
| Decode output | B,16,1,96 | 1536,96,96,1 | 0 |

Prefill Q/K/V are noncontiguous, decode Q/K/V and all outputs are contiguous (singleton query stride can differ without affecting contiguity). The two actual prefill token lengths are32 and512. Real cache-following calls at33/513 and synthetic-cache calls at32/64/128/256/512/544 (also B4/575) follow these formulas. Square prefill is causal; single query sees all KV with causal=False. No external/head mask or attention weights are used.

The observations come from one random-weight Attention instance with the real grouped/full-head/SDPA installers. They are direct source-path layout evidence; no complete ProGen2 model, trained activations, generation, tokens or new kernel was tested. The memory-efficient-attention warning is retained in logs; the selected reference context is Math only.

## Inferred

The installed generic forward is unsuitable as-is for our D96/unequal lengths/heterogeneous strides, as established in `STAGE1_REVIEW.md`. Its running-max/normalizer/accumulator recurrence is reusable. A separate single-query reduction path avoids a multirow dot just to evaluate one query. Neither conclusion establishes performance gain.

## Prototype scope and numerical gate

`fp32_forward.py` implements separate prefill and single-query forward kernels in this experiment directory. Prefill uses two explicit IEEE FP32 dot sites; both paths use FP32 online softmax/output accumulation and masked D128 padding for D96. Every tensor has independent batch/head/sequence/dimension addressing; input pointers already include view offsets. There is no input conversion, external contiguous/copy, autotuner, installed FlashAttention call, backward, integration installer or model entrypoint change. Output allocation/wrapper costs will have to be included in later performance measurements.

`NUMERICAL_PROTOCOL.md` freezes the thresholds and185 deterministic fixture/shape/mask cases before the first target run. `run_correctness.py` rechecks resources and source identity, uses the current Math-SDPA reference at the observed scale and layout, and stops on first failure. It saves raw per-case metrics, maximum-error coordinates/values, finite/layout/input/bitwise-repeat checks, configuration, source manifest and logs; numerical failure also saves tensor evidence. Compiler caches stay below the unique persistent run directory and are preserved even though the handoff archive excludes large cache directories.

The next handoff runs **only correctness**. Success still has status INCOMPLETE with `correctness_passed=true`, because performance is unmeasured. Compilation/numerical failures remain separate verdicts. No bounded tuning or microbenchmark is attempted before reviewing these results. No integration recommendation is currently supported.

## Local checks and unknowns

Python3.10 grammar, real host-wrapper dispatch/argument counts/input identity, decode-mask/output-alias rejection, fixed37x5 case coverage, fixed thresholds and explicit IEEE dot sites passed local checks. A recording launcher was used for wrapper checks; it did not compile or simulate device arithmetic. Local Torch/Triton are absent. Target compilation, numerical stability/error bounds, instruction lowering, net performance and all full-model acceptance remain unknown. No tolerance will be changed in response to a failing run.
