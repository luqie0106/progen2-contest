# Long KV attention: initial local probe

Base: `60357ffb03bb47741bb5932b8409eb7796d2fd81`. This is a prototype and
local probe, not a generation candidate. The submission and capacity-288
route are unchanged.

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

No automatic promotion occurs. A positive local result must be followed by a
candidate integration and the requested full Token, Graph, KV, lifecycle and
four-load gates. If neither tile is shown to be stably faster at all three
positions, do not infer a positive result. No formal ABBA is authorized here.
