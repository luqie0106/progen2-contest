# Load3 N32 four-load exploratory screen: NO_GAIN

The frozen screen at execution commit `119e75d955f46261164e289261c6dc325b904b44`
finished on 2026-11-04. The current integration control was
`48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`; the experiment changes Joined
projection only for `(B,L,G)=(4,32,512)`. It is not in integration or main.

Evidence: `20261104T080001Z-exp-load3-n32-token-f0hvpjya.tar`, SHA-256
`5f890652a83529ef2c54df75c432849ce137d63ac52bf9067bef3f047966736f`.
All six worker stages and the run exited 0. Local offline review using the saved
records, existing checker and execution commit passed. Recorded source hashes,
model/runtime identity, accepted B4 fc_out binaries and N32 binary hashes were
verified by the checker. The N32 HSACO SHA-256 was the same in candidate token,
B1 and B2 stages: `742e97ef17772665b0f2ad40d3b1532212cd48476ea7bd45c2d0b7bbf8bf52dd`.

The two full-token stages produced 9,216/9,216 reference-matching Tokens; all
48 measured full-generation requests produced 55,296/55,296 matching Tokens.
The per-stage records also passed their Graph progression, capture and observed
compiler-backend checks. Intermediate tensor bitwise equality was not required.
This establishes only the observed public inputs and recorded stages; it does
not establish unseen-input equivalence or a separate same-capacity lifecycle gate.

| Load | A1 mean (s) | B1 mean (s) | B2 mean (s) | A2 mean (s) | Pooled reduction | Mirror 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.480472 | 0.486014 | 0.482303 | 0.487160 | -0.071% | -1.154% / +0.997% |
| 2 | 1.259311 | 1.232887 | 1.262061 | 1.269910 | +1.355% | +2.098% / +0.618% |
| 3 | 2.488201 | 2.677500 | 2.688848 | 2.481191 | -7.988% | -7.608% / -8.369% |
| 4 | 0.214722 | 0.215707 | 0.215449 | 0.215921 | -0.119% | -0.458% / +0.219% |

The frozen rule classifies by Load3 because it is the sole N32 request route.
Both mirrors and the pooled mean regress; **NO_GAIN**, stop this candidate and
retain all data. Load2's positive numerical difference cannot establish an N32
benefit because N32 did not run there; B8 fc_out compiled binary identity was
not separately checked by this screen. The measurements are one exploratory
ABBA with one warmup and three samples per load/stage, not official scores or
formal integration evidence. No rerun, sample selection or merge follows.
