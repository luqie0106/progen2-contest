# K-token Graph gfx936 B1 quick screen

Decision: **INCONCLUSIVE**. B1 did not meet the frozen positive gate. Stop here;
B8 and the four-load extension are NOT_RUN. No automatic retry or merge.

Execution branch: `exp/k-token-graph`.
Execution SHA: `dea132641c141469ddfae29df7cc4015a02d3394`.
Base: `73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`.
Runtime: Torch 2.4.1, HIP 6.1.25065, gfx936:sramecc+:xnack-.
Load: B1, prefix=32, generated=256, capacity=288. A is the current integrated
`long_kv_attention` single-token Full-step Graph, not eager inference.

## Full generation performance

Order: A1/C2a/C4a/C8a/C8b/C4b/C2b/A2. Each process used one warmup and three
measured generations. Each row below pools both corresponding processes, with
six samples per configuration. All raw samples are retained in metrics.json.
Generation time includes prefill, replay and output conversion under the
unchanged Benchmark timing rules. Per-token time here is generation time / 256.

| Configuration | Replay calls | Full generation mean (ms) | Mean per output token (ms) | Time reduction vs A |
|---|---:|---:|---:|---:|
| A, K=1 | 255 | 1252.939 | 4.894293 | — |
| C, K=2 | 128 | 1263.978 | 4.937414 | -0.881044% |
| C, K=4 | 66 | 1247.611 | 4.873481 | +0.425224% |
| C, K=8 | 38 | 1260.229 | 4.922768 | -0.581800% |

All three fail the frozen clear-positive requirement: >=1% mean reduction,
both mirror pairs positive, and max(C)<min(A). K4 mirror reductions are
+1.863007% and -1.037284%. A1/A2 means are 1263.620/1242.258 ms, a -1.690538%
change, larger than the pooled K4 signal. This is temporal variation in this
run, not proof of its cause. No candidate has strict sample separation.
K2 mirror reductions are -0.901002%/-0.860743%; K8 are
+0.456085%/-1.637534%. The saved decision remains INCONCLUSIVE because K4 has
a small positive pooled mean but fails the positive gate. It is not a proven
gain, and the decision rule is not changed after observing results.

## Separate replay diagnostics

Values below are arithmetic means of the two instrumented generations per
configuration. Each replay mean includes only full K-step chunks; total spans
also include the single-step tail. These are not the full-generation Benchmark
samples used above. Event spans are stream elapsed time, not summed kernel
busy-time. Host durations can include time blocked inside the HIP replay API;
they do not establish CPU busy-time or an internal driver synchronization cause.

| K | Full K-step replay event mean (ms) | Event time / K (ms) | Host enqueue total (ms) | Host scheduling loop wall (ms) | Device replay event sum (ms) |
|---|---:|---:|---:|---:|---:|
| 1 | 4.888190 | 4.888190 | 1206.272 | 1225.829 | 1246.488 |
| 2 | 9.717034 | 4.858517 | 1206.621 | 1216.750 | 1238.855 |
| 4 | 19.281960 | 4.820490 | 1201.358 | 1206.770 | 1228.975 |
| 8 | 38.681768 | 4.835221 | 1206.777 | 1209.970 | 1232.858 |

Replay count fell substantially while observed host enqueue totals remained
about 1.2 seconds; replay-count reduction alone did not yield a clear end-to-end
benefit. These diagnostics do not identify a runtime root cause.

## Correctness and graph evidence

- Measured full outputs: 6144/6144 Token exact vs public FP32 reference across
  24 generations. Candidate-only measured outputs: 4608/4608. This covers the
  public B1 workload, not the unrun B8 or all four loads.
- Actual counts: A=255, K2=127 two-step + 1 single-step=128;
  K4=63 four-step + 3 single-step=66; K8=31 eight-step + 7 single-step=38.
  Both mirrors agree. Counter=256, position=287, visible=287, all KV FP32.
- Each K capture contains K calls of the existing full decode step. Each step
  selects its own real FP32 restricted-logit argmax and writes the next device
  input. No reference tokens, candidates or speculative decode feed generation.
- There is no intermediate token readback or explicit host synchronization
  between the K steps. A already uses device-side argmax and progression; C
  reduces graph submissions rather than removing an A-side token readback.
  This is not proof that the HIP replay API is nonblocking internally.
- Short/tail/reset requests G=1/2/3/8/9/10/9 passed in all eight workers;
  context overflow was rejected. EOS is outside the original 20-amino-acid
  argmax domain, so the original fixed-length semantics remain unchanged.
- Capture remains in generate/warmup. Initial warmup times varied by process
  and include compilation/capture: A=1.992/4.647 s; K2=4.964/4.970 s;
  K4=5.106/5.089 s; K8=5.362/5.394 s. Do not equate those mixed cold/warm
  process times with isolated capture costs. Recorded compiled-tail backend
  invocations were zero during all measured calls; this is not a whole-runtime
  compiler audit.

## Evidence and validation

Raw archive: `20261103T085102Z-exp-k-token-graph-m6krcu8q.tar` (788480 bytes).
SHA-256: `6d638d42cbf4d69ac86fc700b86e8ec5ef6a6076a2b529b8ee15e6c85334fe25`.
Original server directory:
`/public/home/xdzs2026_b0651/results/tmp/20261103T085102Z-exp-k-token-graph-m6krcu8q`.
All archive member modes are 777. All eight workers and the overall run exited 0.

Server offline check and local saved-evidence recomputation passed. Local
review additionally matched all 41 recorded source hashes to the execution
commit, verified measured raw outputs and every saved short-request suffix,
and confirmed identical recorded rocBLAS, native-extension and tokenizer hashes
across all eight processes. This is the recorded identity scope, not a new
large-scale model/JIT audit. Initial metadata was saved before graph allocation;
its unallocated flags must not be mistaken for post-generation graph state.

The earlier A1 source-guard failure is a separate attempt and has no performance
samples. Its fix did not change the numerical decode step. No integration or
other experiment branch was modified, and no speculative experiment was reused.
