# fc_out on current integration — independent premerge

Base: `integration/fp32-optimized@2ba9c3a83f5585c1a90fee70ff471f9ba1c053f6`.
Branch: `exp/fc-out-current-integration`, created directly from that base; the
existing `exp/fc-out-full-load23@c7957b52fa1ea270c2c594f893667b6bd81e222c`
history is incorporated by a real merge. No cherry-pick or copied feature.

The base already has Load1/4 K16 and Load2/3 scoped F168 Joined plus effective
length / long-KV Attention. The new class directly subclasses that integration.
Only exact `(B,L,G)=(8,32,256)` and `(4,32,512)` bind the unchanged accepted
fc_out split-K4 callable. All other requests retain original fc_out; prefill and
the K16 verifier modules are untouched. Bindings switch before capture, invalidate
the graph on a route change, and do not copy weights or add synchronization.
Load4 restores native bindings before its separate multi-token path. The
constructor's input-independent B1 verifier allocation remains supported.

The experimental default `submission` exports the new class so the exact future
merge entry is tested. A explicitly loads the base's original re-exported class;
all original integration files except this export are byte-identical. Imported
failed experiments remain inactive. Historical `fc_out_full/FULL_MODEL_REVIEW.md`
remains **NO_GO_FULL_CANDIDATE**; its C/B improvement is motivation, not new PASS.

Run `python fc_out_integration/check.py` for CPU routing/cache/gate checks.
Set `PROGEN_MLP_NATIVE_SO` to the previously accepted native extension on the
DCU, then run `python fc_out_integration/run.py`. Both arms explicitly load the
same verified binary. The first DCU attempt at `84dbcc3` stopped after tokens-A
when the JIT extension failed the accepted SHA-256 check. Its evidence is
`20261103T231750Z-detached-5_cg5iav.tar`. The binary mismatch remains unresolved
for that run. This executes new full
public Tokens, the original five-request mixed-route lifecycle, and six extra
same-capacity requests for A/B before a single A1/B1/B2/A2. Same four public loads,
unchanged Benchmark, fresh sequential processes, three warmups and five measured
runs; no Profiler, preliminary screen, sample removal or automatic retry.

Frozen incremental gates reuse the prior fc_out C/B comparison: both Load2/3
mean reductions >=1%, both target mirrors positive, strict sample separation on
both targets; **every load's pooled and each mirror regression strictly <1%**;
sum of the four means decreases. These remain independent of the former
original-integration comparisons. A new base is the purpose of this experiment,
not a revision of any former failed result or threshold. Existing local FP32
atol=1e-5/rtol=1e-4, 162 real-input checks and accepted kernel binaries are reused
only because the kernel and target-path computation are unchanged. New full and
timed Token, actual K16/Attention/Joined/fc_out capture, Graph/KV, compilation,
runtime/model/native/binary identity checks are mandatory.

Source identity and device snapshots are recorded outside timing. Process peak
memory and inactive-route host allocation timings are collected after Benchmark;
their limitations are explicit in engineering.json. No automatic memory PASS is
invented: engineering results and device-state evidence require review alongside
the performance result. The only merge-eligible outcome is all frozen gates plus
that review passing, with remote integration still at the tested base. A moved
integration requires reconciliation and relevant validation before merging.

This runner never merges. The user has authorized merging after actual acceptance;
the agent will perform the Git merge only after reviewing the DCU evidence. Local
checks are not hardware acceptance. integration/main are unchanged at preparation.

Success and failure both print `RESULT_DIRECTORY` and `EVIDENCE_TAR`, with results
under `/public/home/xdzs2026_b0651/results/` and permissions 777 before packaging.
Review the printed directory with:

```bash
python fc_out_integration/run.py --review /absolute/RESULT_DIRECTORY
```
