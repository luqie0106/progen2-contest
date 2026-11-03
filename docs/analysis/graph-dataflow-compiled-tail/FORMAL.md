# Graph Dataflow + Compiled Tail: formal ABBA

Decision: **MERGE_ACCEPT**. One independent A1/B1/B2/A2 session `20261103T022624Z-formal-5st1P4` executed candidate SHA `3b855fce881d97edf899d0bdc7d4af2cff723ff8` against integration control `3321e466a48562fc950f95c0ad7b91ebb06f97cc`. Locally replaying `graph_dataflow_compiled_tail/formal.py --review` reproduced the server decision. All raw evidence remains in `results/20261103T022624Z-formal-5st1P4.tar`; SHA-256 `f16da651509152bd9d4f4c3d21e3113d9e76a7cefe656af89154107b257cdc4c`. Server result directory is `/public/home/xdzs2026_b0651/results/graph-dataflow-compiled-tail/20261103T022624Z-formal-5st1P4` and its `.tar` is alongside it.

| Load | A mean s | B mean s | Reduction | Mirror pairs | All B < all A |
|---|---:|---:|---:|---|---|
| B1/32/256 | 1.794053 | 1.592863 | 11.214298% | both | yes |
| B8/32/256 | 2.280970 | 2.151238 | 5.687599% | both | yes |
| B4/32/512 | 4.338534 | 4.112886 | 5.201007% | both | yes |
| B4/512/64 | 0.651945 | 0.620521 | 4.819935% | both | yes |
| Sum of load means | 9.065501 | 8.477508 | 6.486058% | — | — |

80 fresh measured generations passed 92,160/92,160 public Tokens. Earlier full public Token and lifecycle evidence at `00640e44f09e60e3236a78094a477cf8483d5f7d` was reused after unchanged computing source, input and native binary checks; each side had 4,608/4,608 Token matches. Candidate capture recorded both direct-KV and compiled tail for each public shape; observed Graph progression and stable capture/KV identities passed. Candidate backend compile callbacks occurred in warmup, zero in the 40 measured candidate generations. Checks are observer evidence, not API trace or whole-model bitwise equality. BW/gfx936, Torch 2.4.1, HIP 6.1.25065, FP32 highest, TF32 off, TunableOp disabled. Candidate after-environment recorded an Inductor cache directory absent before. All samples retained, no retries.

The default `submission/solution.py` is a direct re-export of the exact validated candidate class. It adds no computational code; `graph_dataflow_compiled_tail/solution.py` and its runtime dependencies remain byte-identical to the formal candidate. The public benchmark and original baseline are unchanged. No post-merge BW regression was run, and the four-load total is diagnostic, not an official contest score. Historical individual `NO_GAIN` and `NO_GO_A` decisions remain unchanged.
