# Graph Dataflow + Compiled Tail

Base `3321e466a48562fc950f95c0ad7b91ebb06f97cc`; control `cross_module_gemm/solution.py`; combined entry `graph_dataflow_compiled_tail/solution.py`. Real merges: `f67b0d66973c66e03baf0120e2e5366b910ec5ee` combines the base and graph-dataflow premerge `aa391b66ee79db241e5aca3e4d20dd5df660fed0`; `37afc6880f97b642b9cd30d0e0fa5797dc05aeda` merges that with compiled-tail premerge `3a23ab0ffe2b5b75d34724eb5ba0c4fce6840899`. Neither merge had conflicts.

The combined class inherits Dataflow's direct RoPE/KV implementation and initialization. Its step is generated from that implementation, replacing only first LayerNorm and the residual/next LayerNorm boundary. Joined QKV/fc_in, native MLP, Math SDPA, static KV and full-step Graph remain from the existing implementation. Tail compilation uses the PyTorch 2.4.1 Inductor mode adapter, with a backend callback observer so the existing benchmark's `CompileRecorder` can record compilation outside timing; it does not change precision or use a new GEMM/attention algorithm.

On each Graph capture, the worker counts 108 direct RoPE/cache calls and 104 compiled-tail calls across the existing three warmups and capture: 27 and 26 calls per step. This observes path invocation during capture; complete token and graph correctness still require BW. The screen requires at least one observed Inductor backend invocation during benchmark warmups and zero during every measured candidate generation, as well as no measured recapture/KV reallocation. Compiler callbacks are not a device API trace.

Frozen screen: full public four-load Tokens and lifecycle for control and candidate, followed by independent-process A1/B1/B2/A2, warmup=3/repeat=5, all four loads. Require exact measured Tokens, FP32 runtime, capture/path checks and identity checks. Positive iff the sum of four candidate load means is below the sum of control means and no load regresses by 1% or more. This aggregate is a diagnostic comparison, not official scoring. If negative or any gate fails, stop without retry or integration merge. No single-feature test is repeated; this screen compares the combination with current integration only and cannot establish incremental benefit versus either individual feature.

Compiled Tail's original `NO_GAIN` and Graph Dataflow's original `NO_GO_A` remain historical facts; their source evidence and exceptions are unchanged. No hardware test of this combination has run yet.

## 20261103T015053Z-screen-LB298N

At `00640e44f09e60e3236a78094a477cf8483d5f7d`, both full Token stages passed 4,608/4,608 each, their five lifecycle requests agreed, and all seven candidate captures recorded 108 direct-KV and 104 compiled-tail calls. The B1 process stopped after its first warmup capture because the observer looked up `--out` in `sys.argv` after the existing benchmark had replaced that list. No complete B1 timings or mirrored screen verdict exist. A1 samples are retained as failed-session evidence and are not reused in the next screen. Archive SHA-256 `99321362b73cfb8721b84f7265223700f2d789af5c0776baecfda9b63df537b7`.

The observer now retains the worker output directory from its original argument, avoiding any dependence on the benchmark's argument list. The next session reuses only the two completed Token stages from that exact directory after verifying unchanged inference sources, cases, actual native binaries, full outputs, Graph progression, both capture paths and lifecycle; it records the original SHA and reuse provenance. It starts all four timing legs afresh in the frozen order. If reuse evidence or identity differs, stop; no fallback or retry.

## 20261103T020033Z-screen-Njt4jx: POSITIVE_CANDIDATE

Execution SHA `4a3c4dbeecd1876865fa4d4cb5454cd80f25360a`; offline `screen.py --review` independently reproduced the saved decision. The previous complete Token gate at `00640e44f09e60e3236a78094a477cf8483d5f7d` was reused after unchanged inference-source, cases and native-binary checks. Copied token outputs, lifecycle, runtime and Graph progression records match the earlier evidence byte-for-byte. Control and candidate each matched 4,608/4,608 full public tokens; lifecycle checks passed. All 80 new measured generations matched 92,160/92,160 tokens.

| Load | Integration mean s | Combination mean s | Reduction |
|---|---:|---:|---:|
| B1/32/256 | 1.758913 | 1.630741 | 7.286967% |
| B8/32/256 | 2.305260 | 2.154412 | 6.543618% |
| B4/32/512 | 4.344928 | 4.092185 | 5.816973% |
| B4/512/64 | 0.636233 | 0.611452 | 3.894845% |
| Sum of load means | 9.045333 | 8.488791 | 6.152812% |

All four loads and both mirrored pairs favor the combination; the ten candidate samples are below the ten control samples in each load. This is still one mirrored screen, not independent formal ABBA or official scoring. B1 control mean changed from 1.714053 s in A1 to 1.803772 s in A2; the cause is not established. Keep all samples and evaluate stability in a separately designed formal ABBA if pursued. The screen shows improvement vs current integration, not incremental benefit vs either individual feature.

B1/B2 each recorded direct-KV 108 / compiled-tail 104 calls on every public-shape capture; these include the three existing warmup steps plus capture. Compiled-tail backend callbacks appeared in benchmark warmups, with zero during all 40 candidate measured requests. Capture/replay and state advancement are from worker diagnostics rather than API trace; no full-model bitwise claim. Torch 2.4.1/HIP 6.1.25065, gfx936, highest FP32, TF32 off and TunableOp off were recorded. The candidate's after-environment snapshot added `TORCHINDUCTOR_CACHE_DIR` pointing to the local cache. Full run archive SHA-256 `5c86a00a69fe95d7344dd1da7a5db8688d42342e4ffc5748f9062eee8764b464`. No automatic integration merge.

## Independent formal ABBA, frozen before execution

One fresh A1→B1→B2→A2 run on all four loads, warmup=3/repeat=5, with no old performance samples. The existing unchanged Token/lifecycle gate is reused only after source, cases, environment and native-binary identity checks; each measured output is independently checked. Candidate capture must show both paths and stable replay; the compiler observer must report no backend invocations during measured calls. Both control and candidate must preserve Graph capture count and KV pointers throughout each load. FP32 highest / TF32 off / TunableOp disabled remain required.

`MERGE_ACCEPT` requires every load's combined candidate mean >=1% faster, both mirrored pairs faster, and every candidate sample faster than every control sample; also the sum of four candidate means must be below control. All samples retained. Any failed performance condition gives `NO_GAIN`; execution/identity failure gives `BLOCKED`. No retries. The prior screen is not formal ABBA evidence. Upon an independently reviewed `MERGE_ACCEPT`, the user authorizes a true integration merge if the fetched integration control remains the same; otherwise stop and reassess the changed computation.
