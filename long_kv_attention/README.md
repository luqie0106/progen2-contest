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
