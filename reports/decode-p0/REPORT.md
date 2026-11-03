# Decode P0 and existing GEMM candidate review

Decision: retain `cross_module_gemm@3321e466a48562fc950f95c0ad7b91ebb06f97cc`.
The reviewed joined-GEMV specialization remains **NO_GAIN**; no ABBA or merge.
Review date: 2026-11-03. No inference implementation or acceptance threshold changed.

## Correct integrated entry and measurement

The first supplied `decode-profile` archive used `graph_dataflow_fusion@ceef0bc`
and a different native extension. It is not evidence for the integrated entry.
The corrected run uses `cross_module_gemm`, the accepted native extension SHA256
`a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10`,
BW/gfx936, Torch 2.4.1, HIP 6.1.25065, highest FP32 and disabled TunableOp.
Capture observers saw 108 joined/tail calls and zero old QKV/MLP calls per shape
(three dummy warmups plus one capture, 27 layers each). Complete public Tokens
match in all corrected timing and profiling processes. KV capacities remain
288 and 544; eight replays are observed after 128 actual decode replays.

| ms per Decode step | B1/L32/G256 | B4/L32/G512 |
|---|---:|---:|
| Continuous replay submission wall time | 5.592 | 6.405 |
| Unprofiled device timeline span, including gaps | 6.893 | 8.458 |
| Profiled captured device activity interval union | 6.793 | 8.324 |
| Instrumented Linear/GEMM scope | 4.307 | 4.505 |
| Instrumented Math SDPA, inclusive of internal data operations | 1.347 | 2.731 |
| Instrumented small operations, including RoPE/GELU/residual | 1.182 | 1.223 |
| Instrumented independent data operations | 0.483 | 0.530 |
| Per-step synchronized control / instrumented device span | 6.762 / 10.212 | 8.408 / 11.881 |
| Instrumentation perturbation | +51.011% | +41.313% |

Scope identity comes from actual ATen calls and explicit known native/custom
call boundaries, not kernel-name guessing. `aten.linear` and native fc_out form
the Linear/GEMM scope. Empty dropout marker spans and time outside recorded
scopes are not attributed to useful operators. Submission wall time can include
blocking and overlaps device work. Profiled busy time is a separate run from
ordinary timing, with 16 non-Graph/ambiguous activities excluded per workload.

Explicit HIP event nodes were validated on the installed `libgalaxyhip.so.5`
after the ordinary PyTorch Event capture probe failed. Full Tokens also match
for the instrumented real-model requests. Nonetheless, the measured 41–51%
perturbation precludes treating segmented values as the original Graph's exact
budget, percentages or recoverable optimization savings. They suggested GEMM
as a candidate screening priority only.

## Existing candidate: independently verified NO_GAIN

Existing evidence was reused instead of repeating GPU tests or implementing the
same candidate again. Local CPU work below verifies saved real BW outputs; it
is not a new target-device numerical or performance experiment.

| Existing candidate result | B1 / M1 | B4 / M4 |
|---|---:|---:|
| Local projection control -> specialized, microseconds | 83.035 -> 75.379 | 85.864 -> 104.146 |
| Local time reduction | 9.220% | -21.292% |
| B1-only full-generation control -> candidate, seconds | 1.808858 -> 1.769858 | 4.374828 -> 4.375624 |
| B1-only full-generation reduction | 2.156% | -0.018% |

Measured commits: general candidate `79e016133bf82c3e414b00f6a9df59fa9fc323c5`;
B1-only candidate `b88fb0db6e9370e3f5966e858097b282fef1dc88`.
Independent checks cover 243 saved actual inputs / 486 finite FP32 comparisons
at unchanged rtol=1e-4, atol=1e-5; 40 complete local Graph timing samples;
16 full-generation requests / 18,432 exact Token positions; capture routing;
measured Graph object/capture-count/KV-pointer stability; source identities and
compiled artifact hashes. These checks passed. Numerical tolerance agreement
does not imply bitwise equality.

The general candidate fails M4. The B1-only variant routes all B4/B8 shapes to
the original control, but its full screen still fails the frozen rule: at least
one load improves >=2%, and no load's mean regresses. B8 and the second B4 load
have reductions -0.249628% and -0.040096%. These tiny differences do not alone
establish real causal regressions; they still fail the frozen promotion rule.
Retain the optional branch, do not repeat/tune this candidate, and do not promote
it based on local M1 improvement or aggregate mean savings.

## Evidence and reproduction

Corrected P0 and segmentation raw archives are in `evidence/`; compact offline
results are in the three adjacent JSON files. The separate 61 MB GEMM source
package is retained on the operator's server and supplied as an input, not
duplicated here. SHA256:
`dea459b2a451f30c00ab4cd973b29bd558c58518aed213a01dd160c94d402161`.
It contains exactly `graph-gemm-20261102T225037.tar` and
`graph-gemm-b1-20261102T230851.tar`. The first archive's independently verified
SHA256 is `8870a6702387cc25f7104946530b9cceb5e467921ebf4871aa03dc5794a128f2`.
Server package: `/root/progen2-contest/gemm-evidence-review.I40cEZ.tar.gz`.

With Python/PyTorch installed and the two measured commits fetched locally:

```bash
python tools/review_decode_p0_gemm_evidence.py /path/to/gemm-evidence-review.I40cEZ.tar.gz --output /path/to/new-review.json
git diff --check
```

The reviewer loads tensors on CPU with `weights_only=True`, reads tar members
without extracting them, and performs no model loading, compilation or inference.
