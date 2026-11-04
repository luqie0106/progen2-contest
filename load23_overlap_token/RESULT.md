# Load2/3 layer-branch overlap: NO_GAIN

Execution commit `a7efa328e1795f13c6822bd620fc99e0e2fe56bd` tested integration
base `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01` on 2026-11-04. Evidence
`20261104T082108Z-exp-load23-branch-overlap-lhl067pm.tar` SHA-256:
`fb41594ae1b3dc3db913bfcbfc64c839ec198ce3f51abed151622a8329d465ef`.
The run and all six stages exited 0. Offline review independently recomputed
all samples and checked saved source, environment, actual B4/B8 fc_out HSACO,
route, Graph/KV and observed Inductor compiler-backend records.

Full-token stages produced 9,216/9,216 matching public tokens. The 48 timed
requests produced 55,296/55,296 matching tokens. This is finite public-input
coverage, not a general equivalence proof. Intermediate equality was not gated.

| Load | A1 (s) | B1 (s) | B2 (s) | A2 (s) | pooled reduction | mirror reductions |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.480409 | 0.481598 | 0.482792 | 0.482744 | -0.128% | -0.247% / -0.010% |
| 2 | 1.257118 | 3.170934 | 3.145506 | 1.248597 | -152.081% | -152.238% / -151.923% |
| 3 | 2.504264 | 7.093548 | 7.009274 | 2.453777 | -184.443% | -183.259% / -185.652% |
| 4 | 0.216479 | 0.216317 | 0.215736 | 0.215688 | +0.027% | +0.075% / -0.022% |

Neither modified load improved. Frozen decision **NO_GAIN**, retain all data
and stop this candidate without selecting samples or retrying. Load4 did not
use overlap, so its small difference is not attributable to it. This single
ABBA used one warmup and three measurements per load/stage; it is an exploratory
comparison, not an official score. No profiling was included, so neither GPU
resource contention, cross-stream synchronization nor host overhead is proven
to be the cause of the regression. Integration/main remain unchanged.
