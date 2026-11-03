# Capacity-288 direct fallback: BW screen

**Decision: NO_GAIN.** The four-load sum of means fell from 8.513076386 s to 7.975580942 s (6.313763%), but load 4 regressed 1.315357%, exceeding the pre-frozen 1% limit. Do not promote this run to formal ABBA under this policy.

Candidate `adb6ebc9c62263a2e8f4a8e385f7c9662c827130`; frozen control `4e0200a979a5aa45633d5a60180628e131ace8eb`. The candidate uses fused attention for capacity 288 and binds the original control decode step for other capacities. The runner reported success through both full-token stages and all four performance stages; successful `report.json` generation implies the public-reference 4,608/4,608 gate for each side, control/candidate equality, lifecycle, capture-path and graph-progression gates passed. This statement relies on the runner and the supplied output, not an independently reviewed archive of those logs.

| Load | Control mean s | Candidate mean s | Reduction |
|---|---:|---:|---:|
| B1/L32/G256 | 1.588448 | 1.404900 | 11.555% |
| B8/L32/G256 | 2.164254 | 1.782261 | 17.650% |
| B4/L32/G512 | 4.142605 | 4.162524 | -0.481% |
| B4/L512/G64 | 0.617770 | 0.625896 | -1.315% |
| Sum of load means | 8.513076 | 7.975581 | 6.314% |

One mirrored A1/B1/B2/A2 screen, warmup=3 and repeat=5 per stage and load. Raw samples and precise reported means are transcribed from the user's pasted `report.json` into [direct-screen-samples.json](direct-screen-samples.json); these are not the original server result files. Server artifacts remain under `/root/cap288-direct-screen-adb6ebc/`. The four-load sum is a diagnostic aggregate, not an official score.

For load 4, A1/B1 means were 0.623062/0.624164 s and A2/B2 were 0.612478/0.627628 s. This stage drift is evidence of variability, not proof of its cause. The prior wrapped-fallback screen at `0990bc0833178f2df5de5d43118a23eaa22840b5` also returned `NO_GAIN`, with 5.949% aggregate reduction and load 3/4 regressions of 1.404%/1.323%; independent screen times cannot establish that this change caused load 3's improvement. No profiler, official-score computation, full generation beyond this screen, or automatic integration merge was performed.
