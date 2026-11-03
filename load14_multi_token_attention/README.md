# Load1/Load4 multi-token and effective-length attention

Status **NO_GAIN** under the frozen four-load screen. Full Token and routing pass,
Load1/4 improve, and Load3 exceeds the 1% regression gate. See `RESULT_20261103.md`.
Branch `exp/load14-multi-token-attention` starts from the original committed
multi-token feature `2e4762538ee8b7390310075eb6ea754517dfb1c2` and genuinely merges
effective-length attention `87dabfd41edbd56728d142fbfe4ebe8a91a36a7f`.
Both contain latest integration `73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`.

| Public request | Candidate strategy |
|---|---|
| B1 / G256, Load1 | Existing fixed K16 multi-token |
| B8 / G256, Load2 | Complete single-step Graph |
| B4 / G512, Load3 | Complete single-step Graph |
| B4 / G64, Load4 | Existing independent-row fixed K16 multi-token |

Selection depends on public Batch and requested generation length. The four
published workloads are distinguished by these parameters. Inputs continue
through the original tokenizer/validation and generation rules. The dispatcher
uses one model instance and the same generate interface. All output positions
are computed. Source feature files are preserved byte-for-byte.

The candidate combines `multi_token_verification.batched.Solution` and
`cap288_effective_length.solution.Solution` through normal inheritance. The
original lookup, acceptance, row progression and cache-management code execute.
Single-step capacity288 attention uses the validated Tile128 path for B1/B4/B8.
Wide multi-token verification uses the existing FP32 Math SDPA. Multi-query
attention optimization is a subsequent isolated experiment after this routing
combination. The ordinary joined F and fc_out epilogue candidates have separate
branches.

The matched control is effective-length attention without multi-token. The
comparison isolates enabling multi-token on Load1/Load4 against that control.
B1 widths2..17 and B4 widths1..17 are prepared outside generation timing, covering
reachable GELU specializations. K16 is fixed from the existing positive Load1/4
candidate. There is no new policy search.

Run `python -u load14_multi_token_attention/run.py` on an exclusive gfx936.
Both entries first pass all four complete public reference outputs and five
mixed-route requests, ordered Load1/4/2/3/1 with no caller reset between them.
Saved multi-token diagnostics are checked with the existing per-row advancement
checker. Single-step diagnostics use the existing Graph/KV progression checker.
Actual route, KV addresses, capture count, native/source identities and compilation
observations are retained.

Performance uses the unchanged four-load Benchmark with three warmups and five
measurements per load. A0/B0 must improve Load1 and Load4, limit Load2/3 regression
to less than 1%, and reduce the sum of four load means. Only a positive screen
enters A1/B1/B2/A2 confirmation. Both mirrored pairs must also improve Load1/4.
All samples are retained. Complete Tokens, stable measured KV/captures and absence
of measured compilation are mandatory. No retry, automatic integration or formal
score claim. An integration decision follows independent formal ABBA.

Result directories, caches, raw samples, logs, exit code and identity records are
placed under `/public/home/xdzs2026_b0651/results/`. Evidence receives 777 modes
before packaging and RESULT_DIRECTORY/EVIDENCE_TAR are printed on successful and
exception exits. Run `python load14_multi_token_attention/check.py <RESULT_DIRECTORY>`
for offline checks.

Local validation covers request routing, inheritance/method dispatch, frozen
performance gates, diagnostics checks, syntax and source preservation. The recorded DCU run passes complete Token and route correctness. Its performance
screen fails the original gate. A separate same-instance Load3 diagnostic is
available as `python load14_multi_token_attention/diagnose_load3.py`. It directly
compares Attention.generate and the dispatcher on one model, the same weights,
KV buffers and captured Graph. Five fixed A/B/B/A cycles retain ten samples per
arm, with wall and process CPU times. This diagnostic has no promotion rule.
Check its exact result directory with
`python load14_multi_token_attention/diagnose_load3.py --check <RESULT_DIRECTORY>`.
