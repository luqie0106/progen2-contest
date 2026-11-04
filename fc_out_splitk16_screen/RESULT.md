# Split-K16 versus pinned split-K8: NO_GAIN

On 2026-11-04 execution `7f11ded4565ca0b26c80085172450d9b49dbbd98` compared
split-K8 and split-K16 on integration base
`48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`. Evidence archive
`20261104T085824Z-exp-fc-out-splitk16-screen-9j3r91w8.tar`, SHA-256
`eb54da832036456e4f0d0b009e73e67bc5eec223fa59075fe3ab5fe7aa84689c`.

This was a fixed A-then-B screen with one warmup and three complete-generation
samples per load and stage, not ABBA. All four worker stages and the run exited
0; local offline review recomputed the saved report and checked sources, model
and runtime, actual pinned split-K8 control binaries, candidate binary hashes,
Graph/KV and observed compiler backend checks. Two full-token stages matched
9,216/9,216 public Tokens, and 24 timed requests matched 27,648/27,648.

| Load | split-K8 A (s) | split-K16 B (s) | reduction |
|---|---:|---:|---:|
| 1 | 0.489429 | 0.489212 | +0.044% |
| 2 | 1.240956 | 1.269258 | -2.281% |
| 3 | 2.451061 | 2.483197 | -1.311% |
| 4 | 0.216085 | 0.216779 | -0.321% |

The fixed screen yields `NO_GAIN`: neither modified load improves against its
actual pinned split-K8 control. Load1/4 do not use either modified fc_out route;
their timing differences cannot be attributed to the K16 kernel. Fixed order
leaves time drift uncontrolled, and this is not an official score. No retry,
sample selection, integration merge or new ABBA was performed. The previous
split-K8 candidate and its own evidence remain unchanged.
