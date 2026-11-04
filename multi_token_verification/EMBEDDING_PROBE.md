# Prompt-mean embedding Draft: eight-round cost screen

This is a fixed, request-local probe inspired by the placeholder idea in
[Training-Free Multi-Token Prediction via Probing](https://openreview.net/pdf/877efa49fe8d5bbb4e71599d67583d4b55fc5e0a.pdf),
not an implementation of that paper's fused tree. It adds no model weights,
training, tokenizer entries, reference-derived candidates or cross-request
state. Whether a virtual candidate embedding is allowed in the final contest
submission is not established by this experiment.

For each row, the placeholder is the FP32 mean of this request's prompt token
embeddings, calculated inside generation. Each round uses a separate complete
27-layer target pass on `[pending, placeholder]`; its first prediction is the
ordinary next target token and its second prediction is the virtual-embedding
candidate. A separate target verification pass checks `[pending, first, second]`
and commits only the longest exact greedy prefix. The placeholder KV is
provisional and is overwritten by the verification pass; rejected target KV
is hidden by the next logical position. All rows use their own prompt mean.

The two passes are deliberately separate and potentially expensive. The
candidate timer includes target prefill, prompt mean, the whole full-model
probe, draft output synchronization, complete target verification and state
management. `draft_s` is a wall-clock interval covering this full-model probe,
not a CPU-only lookup or pure device time. Results explicitly distinguish
`root_accepted` (the already-computed first target prediction) from
`virtual_accepted`; do not count the former as evidence that the placeholder
predicts a future token.

Run `--stage embedding-probe`: each Load2/3 candidate uses exactly eight rounds.
The full single-Graph control is measured separately; an additional
instrumented full-request control records the boundary where every control
row reaches the slowest candidate row's generated-token count. Candidate
partial timing includes output conversion and other rows may have advanced
further; the control boundary excludes final output conversion and adds a
synchronization. This is a conservative, instrumented comparison, not
same-work ABBA, complete generation or a Benchmark.
Before a fresh run's matched control, the candidate model is released and
garbage collection runs outside timers, then the unused device cache is freed.
This avoids deliberately keeping two target models resident; it does not prove
that the server has enough free resources.

Frozen first-screen rule: each partial candidate must be at least 2% faster
than its matched-progress boundary, with all prefix/FP32/Graph/KV gates passing;
otherwise stop promotion. Even if this conservative screen passes, it is not
proof of speedup or a full-generation result. No automatic retry, widening or
promotion occurs. Load3 inputs duplicate Load2's first four inputs.

`python tools/check_embedding_probe.py` runs an actual `_verify_rows` CPU toy
staging/overwrite check plus divergent-row greedy rollback simulations; it
does not validate the model or DCU. Real device validation and the offline
checker remain required.

## 2026-11-04 failure and control-only diagnostic

The saved run `20261104T045426Z-exp-embedding-probe-68qhx0p1` executed
`80489e358d9641b8089fc1f92638b71178c8a1d6`, completed both eight-round
candidate prefixes and both full controls, then failed with `rocBLAS status 5`
while constructing the matched control with the candidate still resident.
The exception indicates a memory-related library failure, but the exact
resource shortage or instance shutdown cause is not established.

`--stage embedding-control-only --prior-embedding-run <explicit-run>` checks
and preserves that failed result, reuses its exact saved candidates, then loads
only a single control model in a fresh process. It checks saved candidate
prefixes, logical KV and FP32 gates, unchanged relevant candidate computation
source, current Torch/HIP/device identity, and current reference consistency;
it separately records actual matched-control libraries and the prior identity.
No candidate generation is repeated. A new evidence archive includes the
unchanged prior result. If input hashes were absent in that prior run, output
and reference checks do not establish input identity.

The original result stays `failed`; this later control is a cross-run diagnostic
only. Its comparison cannot reinstate the original frozen gate, authorize
promotion, supply a complete candidate run, or become an ABBA result. Binary
hash differences from JIT build paths must be inspected rather than presumed
to imply a changed numerical algorithm. Do not automatically retry on failure.
