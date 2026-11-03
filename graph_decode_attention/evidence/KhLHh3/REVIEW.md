# Candidate A returned-run review

Candidate A is **NO_GAIN**. The real gfx936 run stopped at B1/K544 under the
frozen local performance rule. Review completed on 2026-11-03 in Asia/Shanghai.
The experiment preserves its tested implementation at
`e1fd9f52c00c27d0e7419dc18cd7ae54e27134dc`.

## Execution and evidence

The fixed integration base is `3321e466a48562fc950f95c0ad7b91ebb06f97cc`.
The local control is the entire FP32 Math SDPA attention chain used by that
integration. The candidate is the serial-FMA/full-row shared-memory HIP kernel.
The run used BW gfx936, Torch 2.4.1, HIP 6.1.25065, highest matmul precision,
TF32 disabled and TunableOp disabled.

The returned archive is `graph-decode-attention.KhLHh3.tar`, 16,220,160 bytes.
Its SHA256 is `95ae2bdd5077a6da9ff54d3dfb9f0dc22bfbb1f8caf9c1827c998de35329de7b`.
All 274 archive members have mode 777 and there are zero links.
The exact session is `20261102T152739Z-feat-graph-decode-attention-6fgl7lor`.
Full server/local paths are retained in `archive.json`.

All 34 recorded source files match both the archived source bytes and the
execution commit. The archived attention `.so` matches the loaded binary SHA256
`0cc3e9333ba214c3f5831faeb926156d24d72fb33affa49752040c0d74baa36a`.
The operator log records successful hipcc compilation and loading. It also retains
two void-return warnings per target in the generated HIP translation unit.
The experiment's stop reason is the measured local regression.

## Numerical and operator Graph results

A local CPU reviewer decoded all reference/output/repeat FP32 tensors with the
existing allowlisted FloatStorage reader from the historical pre-scale review.
It checked case order/coverage, finite values, exact repeats and every element
against the original fixed thresholds. Its binary64 error metrics agree with
the device-recorded metrics. This review reads saved bytes using the Python
standard library and executes no model or device operators.

| Saved checks | Count | Result |
| --- | ---: | --- |
| Historical Decode fixtures | 125 | All pass |
| Fixed capacity, mask holes and poisoned invalid KV | 36 | All pass |
| Operator Graph replay with changing lengths/requests | 24 | All pass |
| Total FP32 output values per reference/candidate set | 1,225,728 | All within frozen gates |
| Cases bitwise equal to the Math reference | 107 / 185 | Remaining cases pass tolerance |

Maximum absolute error is `4.76837158203125e-7`, occurring in the generated
B8/K256/large_logits fixture. Maximum case RMS error is
`3.1725112873208784e-8`. The largest elementwise error/tolerance ratio is
`0.006066620075024491`, in the B8/capacity288 Graph request of valid length288.
This ratio is below 0.607% of the permitted elementwise error.
All candidate repeats are bitwise equal to their first output.
The current generated B8/K512/large_logits fixture is bitwise equal to Math SDPA.
The historical saved failure Q/K/V tensors were outside this returned package.

The 24 operator Graph checks cover B1/capacity288, B8/capacity288,
B4/capacity544 and B4/capacity576. Each reuses one captured graph for six
length/request settings, including shrinking/growing lengths and poisoned
invalid KV. `graph.json` records stable Q/K/V/mask/position/output pointers for
all requests, and all saved replay outputs pass the numerical gates.

Input immutability and layout checks are verified as recorded device checks.
Successful-case full Q/K/V snapshots were not saved, so the local CPU review
cannot independently recompute input immutability from before/after input bytes.
The 185 records comprise 161 standalone cases plus 24 Graph requests. Their
coverage differs from the historical 185-case prefill-plus-Decode protocol.

## Local performance

These samples measure the whole attention chain using GPU events around
100 Graph replays per sample. Each shape uses a fixed local A/B/B/A order.
Each side has two raw samples. Synchronized wall samples are also preserved
in `local-timings.json` and the independent review output.

| Shape | Control mean µs | Candidate mean µs | Time reduction | Candidate / control |
| --- | ---: | ---: | ---: | ---: |
| B1/K33 | 59.865565 | 38.698385 | +35.357856% | 0.646421× |
| B1/K544 | 82.668757 | 335.034256 | −305.273124% | 4.052731× |

All raw device samples in µs are retained below.

| Shape | A first | B first | B second | A second |
| --- | ---: | ---: | ---: | ---: |
| B1/K33 | 59.8255586624 | 38.7071800232 | 38.6895895004 | 59.9055719376 |
| B1/K544 | 83.9071464539 | 334.3966293335 | 335.6718826294 | 81.4303684235 |

The frozen local rule stops at any shape regression of at least 1%.
The first long-KV shape exceeds that threshold. The kernel implementation has
serial QK accumulation and serial PV accumulation across KV within one CTA/head.
The measurements establish a long-KV performance limitation of this candidate.
There is no device attribution measurement separating the costs of those loops,
loads, softmax and occupancy in this run.

B4/B8 local timings, kernel-count traces, actual model-input comparisons,
full-model Tokens, full-model Graph integration, full-generation screening and
formal model ABBA all have status NOT_RUN. The stage order and archive content
confirm that only the operator worker started. The short-KV improvement is
insufficient for promotion under the frozen rule.

## Exit status and reproducibility

The operator worker and experiment runner exited 1 following the performance
stop. Log capture exited 0, the saved-output offline review exited 0, and the
bootstrap exited 1 after creating the downloadable archive. These values agree
across `stage-exits.txt`, `bootstrap-exit.txt`, `operator-status.json` and
`run-review.json`.

The numerical implementation and thresholds remain those of the executed
commit. The review adds the returned-run records and updates the experiment
status to NO_GAIN.

To reproduce this CPU-only check after extracting the original archive, pass
the exact extracted session path. The command writes a fresh review JSON.

```bash
cd /private/tmp/progen2-graph-decode-attention
python3 graph_decode_attention/evidence/KhLHh3/review_saved_outputs.py \
  /Users/hualaiwu/Documents/progen2_contest/results/graph-decode-attention-KhLHh3-review/evidence/runs/20261102T152739Z-feat-graph-decode-attention-6fgl7lor \
  --output /private/tmp/graph-decode-attention-KhLHh3-offline-review.json
```
