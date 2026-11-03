# Fixed fc_out split-K4 local probe

Reference: current FP32 native LinearPlan.forward, B4 solution8891/B8 solution9465,
including output allocation, bias copy and beta=1 rocBLAS call in the captured
region. Workload is `[B,1,6144] @ W[1536,6144].T + bias[1536]`, B4/B8 only.

## One new implementation, no tuning

Keep the existing contiguous row-major weights, bias and precision. Four fixed
K partitions each contain1536 terms; each uses24 blocks of64, M tile16/N tile64.
The first kernel has24*4=96 programs, each finishing its own partition without
atomics or inter-program synchronization. A second kernel merges in the fixed
order `(p0+p1)+(p2+p3)` and adds bias. IEEE FP32 dot, no TF32/low-precision casts,
FP fusion disabled. No prepack/transpose, persistent worker loop, GELU or residual
fusion. The partition count/tile/warps/stages are fixed; no fallback or search.

This changes reduction and bias accumulation relative to the native algorithm.
Mathematical equivalence does not imply bitwise output/Token equivalence.
The two-kernel implementation adds96KiB/192KiB scratch per layer for B4/B8,
plus the ordinary24KiB/48KiB output. Graph pool/actual peak memory is not inferred
from that logical scratch count.

## Frozen local gates before hardware execution

Run `python fc_out_splitk4/run.py` on an exclusive gfx936 DCU. It reuses the
unchanged linear-budget sampling helper on the actual validated control trajectory,
all27 layers, Load2 positions32/159/286 and Load3 positions32/287/542.

For each of162 actual fc_out inputs, execute the native reference3 times and the
candidate3 times. Candidate outputs must be finite, allclose to the **first**
native output with atol1e-5/rtol1e-4, and bitwise repeatable across the3 candidate
calls. Record native repeat variation without choosing the closest reference.
Every numerical check finishes before timed sweeps. Failure stops with evidence.
Save all six output tensors per input plus their hashes, allowing CPU offline
recomputation of tolerance/repetition checks via weights-only loading. The full
evidence package contains roughly36MiB of output tensors, not model weights.

Capture one27-layer native Graph and one27-layer candidate Graph per position,
including each arm's actual output/bias/scratch operations. Keep each layer's
output for both arms, check captured candidate outputs against its earlier output
bitwise and native Graph outputs against the fixed reference within tolerance,
both before/after timing. No sampling hooks remain in timed Graphs.

Each arm warms5 sweeps, captures once, then3 paired warm replays. Fixed A1/B1/B2/A2
groups contain20 raw event samples each. These groups are within one process,
**not** fresh-process whole-generation ABBA. Events are stream spans, not summed
kernel busy times or physical bandwidth. All six sampled load/position pairs
must have pooled mean reduction>=5% with both mirrored means positive. No samples
are dropped. Register/spill metadata and HSACO/assembly, when exposed by the
compiler, are retained; missing metadata is unknown, not zero.

`LOCAL_OPERATOR_PASS` does not install the kernel, run candidate full Token
generation, authorize integration or predict end-to-end gains. Candidate full
Tokens and complete-generation performance are explicitly NOT_RUN. A later
independent integration needs its own full numeric/Graph/lifecycle/performance
gates. Existing default entry, four-load rules, Load2/3 merge scope and historical
NO-GO records remain unchanged.

## Reproduction

CPU checks: `python fc_out_splitk4/check.py`. These verify partition/write coverage,
launch/shape contracts, failure gates and JSON statistics with CPU/stubs only;
they do not compile or numerically validate Triton on the DCU.

Launcher records source/model/native identities, runs one worker, retains stage
logs/partial raw data and prints a777-permission evidence tar on success or failure.
Read-only phase-boundary SMI snapshots are retained; `--json` may produce plain
text on the supplied DTK, so no JSON telemetry or exclusivity is inferred.
No automatic retry, tuning, push, merge or promotion.

Offline review: `python fc_out_splitk4/run.py --review /absolute/extracted/run`.
