# Width-17 Joined screen, 2026-11-04

Evidence `20261104T094209Z-exp-load14-k16-cost-1gzwsj_p.tar`, SHA-256
`255f6db6410e2c6de4ac51e537cef1088ed2e601c53985fa1d6eed8e2bed7ac7`;
execution `0665022e7b9b88686b9ba2c583d2c463ae7a426a`. The single-operator
A1/B1/B2/A2 samples pass the predeclared >2% mirrored gate, with finite outputs
and the original `allclose(rtol=1e-5, atol=1e-5)` gate:

| Shape | Control mean | Candidate mean | Mean reduction | Mirror reductions |
| --- | ---: | ---: | ---: | --- |
| [1,17,1536] | 245.328 us | 146.124 us | 40.437% | 39.207%, 41.622% |
| [4,17,1536] | 396.440 us | 206.128 us | 48.005% | 47.917%, 48.093% |

These are stream-event fixed-input operator intervals, not generation savings.
The one saved complete candidate Load1 output matches the public reference and
its verifier route was observed. During the following Load2 request, a compiler
observer count increased and the run stopped with exit 1, as designed; the log
contains the first batch-8 Graph capture but does not identify the compile call.
No Load2 output record was committed, no four-load Token or lifecycle gate
passed, and no generation performance screen ran. Overall: **INCONCLUSIVE**.
The untouched Load2/3 Graph routes had not been warmed before the observer
baseline; they are plausible sources, not an established cause. The follow-up
prewarms those routes and reuses this run's operator samples subject to the
recorded source, environment and cache checks; it keeps the compile gate.

## First resume stopped at native binary identity

Evidence `20261104T100517Z-exp-load14-k16-cost-ofqz0ra0.tar`, SHA-256
`f369c81cf2774c430861f50747e3edb2521e9641f8fdb0289c828017e7d72449`,
execution `27b7159eacd702657d5840424b01fdfd6f095b44`. The log shows Load1,
Load2 and Load3 Graph captures before the native identity gate stopped the
run; no resumed Token gate or generation samples were saved. Exit 1.
The previous loaded `.so` SHA was `2aad7704768463201621806f41c82a3a861530a75f35d8c498cc525443b9910e`;
the copied-cache rebuild produced `8d5111870c86c75a42d03b3444ec52875872c28fd69df305ad77060f45d0bae3`.
Both `native.cpp` and hipified `native_hip.cpp` are byte-identical between
packages; the build files refer to different run-directory source paths.
This evidence does not establish equality of the two compiled binaries.
The subsequent fix copies the original `.so`, verifies the expected SHA, and
loads that copy directly before model construction, following the repository's
existing pinned-extension pattern. It records and verifies the actual loaded
path and SHA; there is no JIT fallback. The operator, Token and compile gates
are unchanged, and the 20261104T094209Z operator samples remain the sole
operator performance evidence.

## Second resume stopped on cache-wrapper uniqueness

Evidence `20261104T101400Z-exp-load14-k16-cost-o_75mizs.tar`, SHA-256
`2fbeb3cb0869ed7d4b9d08437c740ad310c2c8d300985bdeff1d1260e38b93ea`.
The original native library was loaded from the recorded pinned path with its
prior SHA, and the saved Load2/3 control prewarm outputs are exact. Before the
candidate Token gate, the runner rejected extra generated wrappers. Comparing
both width-17 old/new wrappers shows differences only in AOT ID and the
run-directory kernel-path comment; their computation text is otherwise
identical. The extra `triton_.hsaco` in the package corresponds to a generated
1536-wide layer-normalization kernel, not the Joined GEMM wrapper. The prior
seven `triton_.hsaco` hashes are unchanged. No resumed candidate Token gate or
generation performance screen completed.

The uniqueness and whole-cache equality checks were unnecessary and are
removed. Prior sample checks, direct pinned native SHA, FP32, numerical,
full Token, lifecycle, measured compilation and performance gates remain.
All generated binaries are still included and hashed in the evidence package.
The cache listing alone does not establish the identity of the binary loaded by
each call; the resumed generation screen is new performance evidence.

## Full-generation screen: STOP_GENERATION_GATE

Evidence `20261104T102347Z-exp-load14-k16-cost-lw4iwec7.tar`, SHA-256
`bc7eeea58533902b5fa5cfb633a128d28680abcb39bba2097e4f4db60bae2c85`;
execution `88b4677f5e837636fb22bfa1ca2d4312cac0e071`, base
`48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`. Local offline check and an
independent check of all four Token and five lifecycle diagnostics passed;
recorded relevant source hashes match the execution checkout. Prior operator
samples were reused, the prior native binary was directly pinned, and the
recorded compiler counts remained unchanged after preparation.

The candidate enabled compiled Joined only for width-17 B1/B4 verification.
Same-instance full generation A1/B1/B2/A2, three warmups and five measured
requests per load per position, gives:

| Load | A mean | B mean | Candidate slowdown | A1/B1 slowdown | A2/B2 slowdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Load1 | 0.494467 s | 0.525984 s | 6.374% | 6.331% | 6.417% |
| Load4 | 0.216768 s | 0.217463 s | 0.321% | 0.315% | 0.326% |

Load1 samples separate in the slower direction; Load4 samples overlap. All
measured target outputs match, and the candidate path was observed 432 times
per Load1 request and 81 times per Load4 request. Both mirror comparisons for
both loads fail the predeclared improvement gate. **STOP_GENERATION_GATE**;
do not promote this candidate or automatically repeat the screen. The existing
four-load Token check is not a four-load performance ABBA. This is a development
measurement, not an official score.

For context only, per-iteration host enqueue wall-time sums averaged 455.728 ms
(A) and 487.105 ms (B) on Load1; these observer-influenced intervals are not
independent kernel time or definitive root-cause attribution. The operator
screen's prior event savings do not imply a full-generation gain.
