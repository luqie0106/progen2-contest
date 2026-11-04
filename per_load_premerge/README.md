# Per-load positive candidates: premerge pending DCU

Base: `origin/integration/fp32-optimized@48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`.
Branch: `exp/per-load-positive-premerge`. Actual feature histories are merged,
not copied or cherry-picked. Integration/main and the default submission stay
unchanged. Actual candidate entry: `per_load_premerge/solution.py`.

| Request B/L/G | Candidate | Existing complete-generation evidence |
| --- | --- | --- |
| 1/32/256 | retain integration K16 | no new computation |
| 8/32/256 | split-K8 fc_out only | exploratory +4.3505%, mirrors +5.2824%/+3.4245% |
| 4/32/512 | split-K8 fc_out only | exploratory +0.7361%, mirrors +0.8469%/+0.6253%; overlapping samples |
| 4/512/64 | retain integration K16 | no new computation |

The candidate uses the existing exact-request allocator and invalidates the
single-step Graph when bindings change, including equal-capacity requests.
Other requests retain integration behavior. Positive signals are not formal
acceptance; the selected combined entry still needs hardware validation.

## K16 evidence correction

The merged `exp/load14-k16-cost@b9d24bf` is retained as experiment history,
**not enabled**. Its width-17 Joined replacement was already restricted to
Load1/4 verifier calls. In original archive
`20261104T102347Z-exp-load14-k16-cost-lw4iwec7.tar`, `screen.json` contains:

- `operator.load1`: 0.24532785 -> 0.14612392 **ms**, +40.4373%.
- `operator.load4`: 0.39643980 -> 0.20612788 **ms**, +48.0053%.
- `generation.load1`: 0.49446717 -> 0.52598369 **s**, -6.3738%.
- `generation.load4`: 0.21676786 -> 0.21746339 **s**, -0.3209%.

The original `STOP_GENERATION_GATE` remains unchanged. These raw fields do not
show a complete generation improving from 0.2 to 0.1 seconds. Any other result
needs its exact evidence before being attributed to this implementation.

## Frozen validation

`python per_load_premerge/run.py --accepted-cache-archive <accepted split-K4 tar>`
runs fresh-process `tokens-A`, `tokens-B`, then **A1/B1/B2/A2**, all four
complete workloads, three warmups and five samples per load/position through
the existing unmodified `tools/benchmark_inference.py`. No profiler. No retry.
Both arms retain K16, Joined and Attention. Complete public/timed outputs,
five mixed requests, six equal-capacity boundaries, actual capture callables,
Graph/KV, observed compiler gates, original computation source, runtime and
saved loaded kernel artifacts are checked. Both changed loads must have
positive pooled and mirrored gains and strict sample separation; every pooled
and mirrored regression must be strictly below 1%, with lower sum of means.
Load3's weak historical signal does not waive this gate. Failure means stop,
not automatically discard a load and rerun. Engineering and merge remain
manual review decisions even after a performance pass.

Set `PROGEN_MLP_NATIVE_SO` to the already accepted native extension. The cache
archive must be the exact accepted `20261103T235507Z-detached-2_6e3lnl.tar`,
SHA-256 `a1f740f764182f7acf4ff9d29efd112ee817ac40e1e4a7b531f7eb8b82557426`.
No automatic discovery of old results or JIT fallback is used.

Success/failure artifacts go under `/public/home/xdzs2026_b0651/results/`, are
set to 777 before packing and print `RESULT_DIRECTORY` and `EVIDENCE_TAR`.
Check exactly that directory with
`python per_load_premerge/run.py --review <RESULT_DIRECTORY>`.

Local checks: `python per_load_premerge/check.py`,
`python positive_load_candidates/check.py`,
`python fc_out_splitk8_token/check_routes.py`,
`python fc_out_splitk8_token/check_review.py`, `git diff --check`.
These are CPU logic tests, not DCU acceptance or completed Benchmark/ABBA.
