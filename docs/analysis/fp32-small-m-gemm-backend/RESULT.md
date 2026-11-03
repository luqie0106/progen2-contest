# Joined hipBLASLt local screen: NO_GAIN

Real gfx936 run `20261103T061815Z-MjrQd0`, execution
`d01117a28c150b2e47feb9236ee1a71c8d45872b`, base
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`; exit 0. Source hashes
recorded in the result match this checkout. Archive SHA256
`3991da40c64147f7d000503cd775113539c9391b485ce24db8a91980bc796455`.
Raw result: `result-20261103.json`. Original archive supplied separately.

One hipBLASLt FP32 heuristic candidate versus the compiled joined linear and
existing bias add, Graph replay, six alternating rounds of 100 replays. Values
below are medians of the six per-replay device-time samples in microseconds.

| M | Triton + bias | hipBLASLt + bias | hipBLASLt time increase |
|---|---:|---:|---:|
| 1 | 79.039 | 153.784 | 94.57% |
| 4 | 79.572 | 153.468 | 92.87% |
| 8 | 79.894 | 153.790 | 92.49% |

The observed baseline included `triton_` and a separate ATen add; the candidate
used a `Cijk_...MT16x32x16...GSU1...` kernel and a separate ATen add. The
hipBLASLt heuristic selected zero workspace; Graph capture/replay passed for
all three shapes. Each compared output had max absolute and relative difference
0, finite values and matching output layout, both before and after replay, for
these sampled inputs. Runtime recorded FP32 highest and TF32 off.

The probe constructed the same compiled linear with the integrated options and
used the layer-0 joined weight plus real inputs captured from the older
`cross_module_gemm` eager control, not from the current long-KV full-model
Graph. Likewise, the out_proj observations are from that eager control: M1/4
had DtoD copy, `Cijk_S` and an ISA936 GSU4 Cijk kernel; M8 had DtoD copy
and an ISA936 GSU1 Cijk kernel. They do not independently identify the kernel
in a current full-step Graph. Device exclusivity was not recorded in the
archive. One heuristic candidate and one session do not exhaust hipBLASLt;
the observed lack of gain does not justify integration, A4 or full-model tests.
No full-model Token or official benchmark was run.
