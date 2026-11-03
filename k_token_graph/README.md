# K-token Graph B1 screen

Base: `origin/integration/fp32-optimized@73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`.
Independent branch: `exp/k-token-graph`. Integration and speculative experiments
are unchanged. Current control entry is `long_kv_attention/solution.py`.

The only shared change extracts the existing replay loop into `_replay_decode`.
The candidate subclasses the current integrated entry and captures its unchanged
`_step` K times in one HIP Graph. Each step consumes the previous FP32 restricted
argmax through the existing device input buffer; position, visible KV and output
counter advance on device. No host token access occurs between decode steps in
either A or C. The experiment reduces replay submissions, not eager launches.

Prefill produces the first token. For remaining steps, replay full K chunks and
use the original single-step graph for the tail, without overgeneration. B1/G256
expects A=255 calls; K2=127+1=128, K4=63+3=66, K8=31+7=38.
Tiny allocations cap dummy capture width at capacity. Context overflow is rejected
by the inherited generate method. Original greedy semantics restrict selection
to the 20 amino acids; EOS is excluded and generation returns exactly G letters.
No EOS stopping policy is added to this fixed-length interface.

Capture, warmup of capture, and allocations remain inside generate; initial
constructor/compiler behavior is inherited unchanged. Each shape retains the
single-step and K-step graph, each with its own allocator pool. This increases
capture time and memory; the unchanged Benchmark records initial warmup time.
No timing work is moved outside its existing timing boundary.

Run `python tools/run_k_token_graph.py` on gfx936. It runs fresh processes in
order A1/C2a/C4a/C8a/C8b/C4b/C2b/A2, one warmup plus three full-generation
samples per process, using the unchanged Benchmark and public B1 reference.
It then performs a separate instrumented generation and short/tail/reset checks.
Public reference tokens are used only after generation to validate outputs.

Metrics: full generation and its per-token mean come from uninstrumented
Benchmark samples. Per-replay HIP event spans and host enqueue/loop times come
from the separate diagnostic run. Device events measure stream elapsed time,
not kernel busy-time. Diagnostic instrumentation can introduce host gaps; its
full generation time is not used for promotion. Capture and diagnostics may
synchronize; the production replay loop does not synchronize between tokens.

Frozen screen rule: a K is clearly positive only with >=1% mean end-to-end
reduction, both mirrored comparisons positive, and max(C)<min(A). No positive
mean for all three K means NO_GAIN. Otherwise ambiguous evidence means
INCONCLUSIVE. A clear B1 positive is still INCONCLUSIVE pending implementation
and validation of B8 and all four loads; the script reports `b1_positive=true`.
No B8, profiler, automatic retry or merge is performed in this initial screen.

Raw results, worker logs, exit codes, source/native identities and outputs are
saved under `/public/home/xdzs2026_b0651/results/tmp`. On success or Python-level
failure, a downloadable `.tar` is written with 777 artifact permissions; symlink
targets (model/shared caches) are not chmodded. Offline review:
`python tools/check_k_token_graph.py --run <this-run-directory>`.

Local verification: CPU FP32 recurrent-token/KV scheduling and all tail lengths,
plus the existing CPU toy model versus dynamic-KV reference. This does not
validate HIP capture, gfx936 kernels, real model tokens or performance.

First server attempt `20261103T084442Z-exp-k-token-graph-03knpixb` stopped
at A1 import, before model loading, capture or performance sampling. The existing
cross-module dependency guard hashes the entire full-step source, including its
host replay loop. The reviewed change only extracts that loop; reversing the
extraction produces an AST identical to the frozen integration class (including
the complete `_step`). The guard is retained and re-frozen to the new source SHA.
The local regression now exercises the actual joined/compiled-tail import chain.
The original failed evidence remains separate from the next server attempt.

Hardware screen completed at `dea132641c141469ddfae29df7cc4015a02d3394`:
all B1 measured Tokens and progression checks passed; no K met the frozen
positive gate. Conclusion: INCONCLUSIVE. B8/four-load extension is NOT_RUN;
no retry or merge. See [measured results](../reports/k-token-graph/RESULT.md)
and `reports/k-token-graph/metrics.json` for raw timings and diagnostic metrics.
