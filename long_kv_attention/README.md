# Long KV attention: initial local probe

Base: `60357ffb03bb47741bb5932b8409eb7796d2fd81`. The experimental candidate
entry is `long_kv_attention/solution.py`; the default submission and the
capacity-288 route remain unchanged until validation.

The fixed cache has shape `[B, H, capacity, 96]`. The current decode passes
the whole cache and a capacity-sized boolean visibility mask to math SDPA.
The caller does not slice K/V as the position advances; whether the backend
internally pads or skips any work cannot be determined from this source alone.
The prototype uses the device position to loop over only the required
128-position tiles, with FP32 online softmax and no split-KV or atomics. It
uses fixed cache shapes and does not materialize a 1024-position cache.

`launch.py` runs one local probe and packages its result even on failure. It
first verifies the complete control load-3 output, then samples the actual
first-layer query and cache from that generated trajectory at positions 32,
288, and 542. Each comparison measures 100 calls per graph replay in three
samples and records numerical error, strides, CPU-visible copy/clone operators,
and available compiler register/spill metadata. Tile 256 is tried for an
individual position only if tile 128 fails that position's preliminary
numerical or timing check. These samples are a local screen, not a full-token
or whole-generation validation of the candidate. A result containing an
unmeasured tile/position combination cannot establish that tile's stability
across all three positions. Missing spill metadata is unknown, not zero.

The DCU local gate `20261103T050844Z-exp-long-kv-attention-myd_7gxv` used
kernel SHA-256 `4571fa33f56e63178fcd2551681c24bd5305c46238b74c29e1b4e4e94ca095d3`.
All three tile-128 samples per length beat math SDPA, with maximum absolute
error at most 4.77e-7 and reported spills 0. These are local measurements.

`launch_screen.py` runs full public Token and long-request lifecycle checks
for control then candidate, followed only on success by the four-load screen.
It observes route dispatch, replay state and compilation. The preregistered
performance policy requires load 3 reduction >=5%, load 1, 2 and 4 regression
strictly below 1%, and a lower sum of means. A positive screen does not
authorize formal ABBA or integration. Failure retains the evidence archive.

## 2026-11-03 DCU screen

`POSITIVE_CANDIDATE` at execution SHA `dca639dbc20ba4cb978f619694143623bf740cac`.
The source hashes recorded in the archive match this checkout. The local
archive is `results/20261103T051607Z-exp-long-kv-attention-_gwm81zq.tar`,
SHA-256 `e7a6d680ba815acbc87d72d78fcf24e80226577c0635a6bad2a97366c8bb7210`.
All six processes succeeded. Four public loads matched 4,608/4,608 tokens for
both control and candidate; all five long/short lifecycle requests matched.
Capture observations retain cap288 for loads 1/2 and show the long candidate
for loads 3/4. Replay, KV progression and compile-observation checks passed.

| Load | Control mean (s) | Candidate mean (s) | Reduction |
| --- | ---: | ---: | ---: |
| B1/L32/G256 | 1.267725 | 1.246135 | 1.703% |
| B8/L32/G256 | 1.607927 | 1.620729 | -0.796% |
| B4/L32/G512 | 3.802105 | 2.787363 | 26.689% |
| B4/L512/G64 | 0.575419 | 0.486819 | 15.397% |

The sum of the four means fell 15.333%. Load 2 is within the <1% regression
limit but close to it. This is a single screening session; it is not formal
ABBA, a contest score, or authorization to integrate.

## Authorized formal ABBA

Run `python3 -u long_kv_attention/launch_formal.py` on an exclusive BW DCU.
This starts four fresh processes in A1/B1/B2/A2 order, with 3 warmups and 5
measured calls per load and process. The full-token and lifecycle evidence
above is reused only when the computation sources, model, public cases,
environment, actual libraries and JIT binary match. A JIT hash mismatch is
an identity mismatch requiring inspection or revalidation, not proof of a
changed algorithm. Every measured output still has to match the public tokens;
capture routes, KV progression and observed compilation are checked again.

The frozen decision rule matches the screen: load 3 >=5% reduction, load
1/2/4 regression <1%, and a reduction in the sum of four means. Mirrored
differences and sample separation are recorded as diagnostics, not additional
pass criteria. Only one formal ABBA session is authorized; a pass does not
authorize integration or any further ABBA session.

### Result

`FORMAL_ABBA_PASS` at execution SHA
`1bdb8e6eb638f18c5f3ca81c5279a6af3a03fe05`. The locally reviewed archive is
`results/20261103T053048Z-exp-long-kv-attention-i1hsb1tw.tar`, SHA-256
`462d0a94df9fed43890e842c8b843e26c34c05b3b4331b6b6ca265df6bd2f638`.
All four processes, capture routes, measured-token checks, KV/Graph progress,
observed compilation checks and frozen runtime/source identities passed.
The unchanged computation reuses the previous 4,608/4,608 full-token and
five-request lifecycle evidence.

| Load | Control mean (s) | Candidate mean (s) | Reduction |
| --- | ---: | ---: | ---: |
| B1/L32/G256 | 1.255574 | 1.266404 | -0.863% |
| B8/L32/G256 | 1.623529 | 1.599728 | 1.466% |
| B4/L32/G512 | 3.814151 | 2.778337 | 27.157% |
| B4/L512/G64 | 0.584648 | 0.483875 | 17.237% |

The sum of means fell 15.795%. Load 1 is inside the preregistered <1%
regression limit but close to it; its mirrored differences do not both favor
the candidate and samples are not separated. Loads 2/3/4 favor the candidate
in both mirrors and have full sample separation. The latter are diagnostics,
not additional pass criteria. This is one formal session, not an official
contest score or authorization to integrate.
