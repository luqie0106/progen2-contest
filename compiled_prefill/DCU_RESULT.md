# BW compiled prefill screening

Result: **NO_GAIN**. Results were supplied by the user from the BW server; the raw server log is not included. Code tested: `271778c`. PyTorch 2.4.1, HIP 6.1.25065, Triton 3.0.0, gfx936. The requested precision was FP32 highest with TF32 disabled; these runtime settings were not recorded by the screening script and remain unverified.

The compiled region is the two MLP linear operations, shared across layers with fixed-shape specialization for B4/L512. The existing custom Triton GELU executes outside compilation. The earlier full-MLP attempt failed when its `enable_fp_fusion` keyword reached the Inductor launcher.

Five measured calls per configuration; values below are individual medians in milliseconds. Device intervals and host times are distinct metrics and must not be added together.

| Load | Configuration | Prefill device | Decode device | Other device | Device span | Host total |
|---|---|---:|---:|---:|---:|---:|
| B1/L32/G256 | baseline | 23.595 | 1764.879 | 1.295 | 1789.594 | 1790.368 |
| B1/L32/G256 | candidate (eager route) | 23.932 | 1704.433 | 1.089 | 1729.475 | 1730.338 |
| B4/L512/G64 | baseline | 114.792 | 536.205 | 2.485 | 652.994 | 655.076 |
| B4/L512/G64 | candidate | 114.552 | 535.080 | 2.596 | 651.977 | 654.215 |

Load 4 baseline prefill is 17.58% of the device span. The candidate reduced prefill by 0.240 ms (0.21%) and host total by 0.861 ms (0.13%); both fall short of the predeclared 5% and 2% thresholds. No four-load ABBA was run.

The local MLP comparisons completed without assertion failure, and complete generated tokens matched the same-run baseline for Load 1 and Load 4. This is not a four-load comparison against the official reference. Dynamo counters remained at two captured calls and two unique graphs before and after screening; this alone does not rule out every form of compilation or autotuning. Layout conversions and kernel launch counts were not measured. Decode graph and the official benchmark were not changed.

Run `python -u tools/run_compiled_prefill.py` on the target server; `--baseline-only` performs the split without compilation. See README for scope and limitations.
