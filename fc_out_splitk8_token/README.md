# Load2/3 fc_out split-K8 complete-generation screen

Base: `integration/fp32-optimized@48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`.
The separate diagnostic branch `exp/load23-decode-profile` is actually merged
only to reuse the accepted split-K4 cache preparation. The accepted default
submission and earlier experiments remain unchanged.

The candidate is one new fixed FP32 implementation of the currently integrated
Load2/3 fc_out: eight K partitions of 768 elements, each processed as twelve
K64 blocks, followed by a deterministic pairwise FP32 reduction and bias. It
preserves the original weight layout and uses no low precision. Its 192 partial
programs replace the accepted split-K4 implementation's 96; increased
parallelism is a hypothesis, not evidence of speedup. It changes FP32 reduction
order, so intermediate tensors are not required to be identical. The final
complete generation Token comparison is decisive. The physical scratch and
peak memory must be measured on hardware; partition count alone does not
establish memory impact or cache/bandwidth behavior.

Only the exact existing fc_out routes `(B,L,G)=(8,32,256)` and `(4,32,512)`
use the candidate. All other requests retain integration behavior, including
Load1/4 K16. A subsequent candidate can keep only the load with a measured gain.

## Fixed screen

`run.py` runs `tokens-A`, `tokens-B`, `A1/B1/B2/A2` sequentially in fresh
processes. It checks all four complete public outputs in the token phases and
all measured outputs, with one warmup and three timed requests per load per
stage. The original reset and synchronized generate timing boundary is retained.
Actual routing, model/runtime identity, accepted native extension and control
split-K4 HSACOs are checked; candidate split-K8 HSACOs and hashes are recorded
and independently rechecked. Observed Inductor compile calls and Graph capture
counts are checked outside measured calls; this observer does not cover every
possible compiler. Both candidate and control use the accepted split-K4 cache
where applicable. Failures stop and retain logs, partial records and evidence;
there is no automatic retry, sample selection or merge.

A positive pooled mean reduction in either modified load marks that load as
`SCREEN_CANDIDATE`. Results for every load and both mirrored comparisons remain
visible; a small positive result may be noise. If neither target load improves,
the result is `NO_GAIN`. This one-warmup/three-sample experiment is not a formal
four-load Benchmark or official score. Candidate signals need subsequent
independent lifecycle, same-capacity switching, Graph/KV, complete Token and
four-load unprofiled performance review before any integration decision.

## Local checks

`python fc_out_splitk8_token/check_routes.py` checks that the eight K ranges
cover all 6144 input positions exactly once and exercises actual parent fc_out
binding transitions with CPU fakes. `python fc_out_splitk8_token/check_review.py`
checks final Token rejection and per-load candidate classification on synthetic
records. Neither test compiles or executes the Triton kernels or proves DCU
accuracy/performance.
