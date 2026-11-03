# FP32 fused decode attention: BW local screen

**Decision: NO_GAIN.** The B4, capacity-544 candidate median was 164.62 µs versus 116.13 µs for math SDPA, a 41.8% latency regression. The screen stopped at that case under the pre-existing stop rule; the candidate was not integrated and is not eligible for full-generation timing or ABBA.

Tested candidate: `95cf2adf5407a4aaa3a8b404dc20dfbad5bbc6ad`, based on integration `3321e466a48562fc950f95c0ad7b91ebb06f97cc`. The results below are transcribed from the server output supplied by the user, whose source log is `/root/fp32-fused-decode-screen/fused-decode-screen-retry.log`; the raw log is not included in this commit. The test was run on the user's BW server. Hardware/software specifications were supplied in the task; the log itself does not establish the GPU model or full software versions.

## Local timing

GPU-event medians below are microseconds per graph replay, after warmup, with alternating A/B order. A is FP32 math SDPA, B is the fused kernel. These replay spans can include host submission gaps and are not pure kernel execution times or full-model latency.

| Batch | KV capacity | Visible positions at capture | A µs | B µs | B latency change |
|---:|---:|---:|---:|---:|---:|
| 1 | 288 | 33 | 62.85 | 42.89 | -31.8% |
| 1 | 288 | 287 | 68.53 | 38.30 | -44.1% |
| 4 | 288 | 33 | 87.50 | 47.49 | -45.7% |
| 4 | 288 | 287 | 89.38 | 48.08 | -46.2% |
| 8 | 288 | 33 | 122.79 | 70.07 | -42.9% |
| 8 | 288 | 287 | 122.47 | 70.10 | -42.8% |
| 4 | 544 | 33 | 116.13 | 164.62 | +41.8% |

For the graph replay correctness check, Q was changed and the final mask bit was flipped before timing. The visible-position column describes the original model snapshot, not the mutated mask used during timing. The 544-capacity snapshot had only 33 originally visible positions; it demonstrates a fixed-capacity regression, not a measured long-effective-context case. The later 544 snapshot and both 576 snapshots were not measured after the stop.

## Correctness and scope

- The seven measured snapshots passed `torch.allclose(atol=1e-5, rtol=1e-4)` with finite outputs. The largest reported absolute error was `5.736947059631348e-7`; the largest reported relative error was `0.007272707764059305` (relative error is sensitive to near-zero reference values).
- Empty mask, one visible position, NaN Q, Inf Q, and masked NaN K checks passed for those snapshots with the script's `equal_nan=True` comparison. Earlier testing of commit `1d52578` found that target math SDPA returns NaNs for a fully masked row while the candidate returned zero. Commit `95cf2ad` changed the candidate to follow this observed target behavior.
- Standalone graph capture/replay succeeded for all seven snapshots, and after Q and mask changes the replay output changed and matched math SDPA within the local tolerance. This is not a full-step model graph integration test.
- The candidate's source launches one Triton kernel per call and allocates no global intermediate other than output. Actual SDPA kernel launches and intermediate tensors were not measured. Q, K and V came from layer 0 of the integration decode path; Q is FP32 `[B,16,1,96]`, KV is FP32 `[B,16,capacity,96]`, and the boolean device mask controls visibility.
- The candidate pads capacity 544 to 1024 for its parallel reduction, which may contribute to the regression; the bottleneck was not profiled or established.
- No full Token comparison, complete-generation screen, or formal ABBA was run. No integration/main merge was performed. Short-capacity local gains do not establish full-generation gains.
