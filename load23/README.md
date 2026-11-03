# Independent Load2/Load3 screens

Frozen available integration: `73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`.
The remote integration SHA was verified through the user-provided port-7890
proxy after the initial offline preparation; it matches this frozen base.
The server setup refuses a different remote base.

Two separate arms; never enable them together in this experiment:

* `joined`: unchanged F=168 ordinary kernel from the persistent experiment,
  reused by a real merge of `exp/persistent-decode-kernel@7581a69`. No P80
  dispatch; only `_joined_projection` changes. This is a new evaluation of F,
  not a relabeling of the earlier persistent NO_GAIN.
* `attention`: existing Tile128 effective-length online-softmax kernel,
  dispatched only for B8/capacity288. B1 and long KV retain the integrated path.
  This changes reduction order and therefore requires new full Token gates.

Neither default submission nor existing control/calculation/benchmark code changes.
No GPU results exist for these candidates yet. CPU tests use a Triton import stub
only where Triton is absent: no compilation or numerical validation is implied.

`python load23/check.py` checks actual generated-step import/source guards,
candidate dispatch across shape switches, F168 routing and performance-policy
failure cases. `python load23/run.py --variant joined` runs a single local gate
and, only on pass, full reference/lifecycle gates followed by A1/B1/B2/A2.
Use `--variant attention` for the independent second experiment. `--local-only`
stops after the local gate. The two commands must run sequentially on an exclusive DCU.

Local sampling uses the actual control trajectory at layers 0/13/26 and positions
32/159/286. Joined checks B1/B4/B8, exact sampled tensors, >=1% aggregate reduction
per batch and no sampled regression >=1%. Attention checks B8, FP32 allclose with
atol=rtol=1e-4, >=3% aggregate reduction and no sampled regression >=1%.
Each isolated operator Graph contains 100 calls; 10 ABBA rounds yield 20 event
samples per arm. Only these operator measurements reuse sampled inputs. Full
generation always computes the actual request and validates every output Token.
The microbenchmark has no cross-layer weight rotation and is not an end-to-end
prediction; whole-model gates are necessary.

Full screen freezes 3 warmups and 5 measured calls in each of four fresh processes.
For joined, Load2 and Load3 must each reduce mean time >=1% with both mirrors
positive. For attention, Load2 must meet that target. Every other load must regress
<1%, and the sum of means must decrease. Sample separation is reported separately.
Public/timed Tokens, five-request lifecycle, Graph/KV and compile observations,
actual native binaries/libraries and model identity use the existing full-Graph
worker and long-KV evidence checks. Compilation is warmed by the existing capture
warmups; no compiler is permitted in measured generation. There is no retry,
parameter search, profiler, merge or automatic next experiment.

Every success, NO_GAIN or failure is packaged in one 777-permission `.tar` under
`/public/home/xdzs2026_b0651/results/`. Do not rerun a failure to seek a passing
sample. Inspect the explicit stage log and keep all original samples.
Recompute a successful or NO_GAIN package with
`python load23/check.py --run /absolute/path/to/extracted/run`.
