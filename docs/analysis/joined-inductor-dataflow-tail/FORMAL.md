# Joined Inductor GEMM on integrated Graph: formal ABBA

Decision: **MERGE_ACCEPT**. BW execution `3bb28d1bc3497848e5d99510bb149799c4626122`, integration control `4e0200a979a5aa45633d5a60180628e131ace8eb`. The candidate composes `joined_gemm_inductor` with `graph_dataflow_compiled_tail`; the control is the latter unchanged. The frozen policy requires all four pooled medians >=1% faster, both matched process medians faster and complete sample separation. One A1/B1/B2/A2 run, all four public loads, three warmups and five measurements per process/load, passed.

| Load | Median reduction |
| --- | ---: |
| B1 L32 G256 | 7.226237% |
| B8 L32 G256 | 7.915154% |
| B4 L32 G512 | 6.729725% |
| B4 L512 G64 | 7.162824% |

Both fresh full Token stages matched all 4,608 reference tokens, and the five lifecycle requests matched. All 80 timed requests matched 92,160/92,160 tokens. Every load passed paired medians and full sample separation. Capture path counts, Graph progression and stable capture/KV were checked; FP32, native extension, model and loaded library identities were checked by the runner. Measured callback counts were zero for the existing compiled tail; that observer does not cover the joined GEMM. No second formal session, exclusive device occupancy, full-model bitwise equality or official contest score is claimed.

Source hashes in the archive match the measured commit. The archive contains per-process benchmark results and logs, Token outputs, capture and lifecycle evidence, environment, source and native identities, policy and raw timing samples. Offline `run.py --review` reproduced `MERGE_ACCEPT`. Archive SHA-256: `2c764dea2f6ec7944f9417eddf47e3a783ac9c35e81335e356712d0722b4a223`. The preceding `KxlZ8R` session stopped before any Token or timing worker because unrelated untracked archives triggered the initial clean-tree guard; no measurement was reused.

This evidence is relative to `4e0200a`, not relative to baseline or a field-best score. Updating `submission/solution.py` to re-export the already measured candidate changes selection only; no post-merge DCU regression is claimed.
