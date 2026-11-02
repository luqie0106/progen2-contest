# Joined-slice bias/GELU: NO_GAIN

Real DCU session: `graph-cross-module-20261102T224614`.
Execution SHA: `356bc09717993db7caa431f9233818f990256326`.
Control: `graph_dataflow_fusion`; candidate: `graph_cross_module_dataflow`.
No inference source changed after this session. No integration/main merge.

## Numerical / Graph

Real gfx936, Torch 2.4.1, HIP 6.1.25065, FP32 highest, TF32 disabled,
TunableOp disabled. Gate and both screen processes exited 0.
All 22 recorded source hashes match the local execution sources. Runtime and
native library identities match across the three processes. The loaded extension
is the accepted `a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10`.

- 9 random strided eager/Graph replay checks passed, including input immutability.
- 108 actual joined-input bias/GELU bitwise comparisons passed.
- Four public full-generation Token requests passed: 4608/4608 tokens.
- Alternate-input/repeat request isolation passed.
- Both screen sides' measured full outputs match references. Graph progression,
  capture counts and KV pointers are consistent with the saved requests.

This proves the recorded operator/Token checks, not full-model bitwise equality.
The read-only checker `tools/check_graph_cross_module.py <session>` returned
`OFFLINE_PASS: NO_GAIN`. Raw means, threshold decision, source identities and
native/environment agreement were independently checked from the saved files.

## Real four-load screen

Unmodified full generate Benchmark, warmup=1/repeat=2, no Profiler.
Positive reduction means candidate faster. Every raw sample is retained.

| Load | Control mean s | Candidate mean s | Reduction |
| --- | ---: | ---: | ---: |
| B1/L32/G256 | 1.629362 | 1.636362 | -0.429591% |
| B8/L32/G256 | 2.201585 | 2.166580 | +1.589972% |
| B4/L32/G512 | 4.214270 | 4.163666 | +1.200769% |
| B4/L512/G64 | 0.616106 | 0.624688 | -1.392931% |

The frozen screen requires at least one load >=2% reduction and no load regression
>=1%. Both conditions fail: best improvement is 1.589972%, while Load 4 regresses
1.392931%. Decision: **NO_GAIN**. Formal ABBA: **NOT_RUN**, correctly stopped after
the negative screen. No automatic retry, filtering or relaxed threshold.
This small screen does not establish a stable regression magnitude or its cause.
The static removal of 27 bias launches is not a measured kernel count; this run
contains no new Profiler evidence. Reducing source-level materialization did not
produce an acceptable end-to-end improvement under the frozen rule.

## Evidence preservation

Original local archive:
`/Users/hualaiwu/Documents/progen2_contest/results/graph-cross-module-20261102T224614.tar`

Original server archive:
`/public/home/xdzs2026_b0651/results/graph-cross-module-20261102T224614.tar`

Archive SHA256:
`070cc43ef9a9452f35c7659c33ec284f1f0a45ba1c545da18648c8bb4125bdbf`.
All non-symlink tar members have mode 777. Downloaded local archive mode is 644;
this does not change the archived permissions or numerical/performance evidence.

The sibling session directory preserves all non-cache files from the archive,
including full output strings, raw Benchmark JSON, logs, exits, numerical checks,
source/runtime/environment identities and the original review.json. Triton cache
artifacts remain in the intact original archive; they are not committed to Git.
No further DCU command is required for this rejected candidate.
