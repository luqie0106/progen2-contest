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
The candidate model remains resident while the matched control is measured;
there is no concurrent candidate inference, but the additional resident memory
may affect the comparison.

Frozen first-screen rule: each partial candidate must be at least 2% faster
than its matched-progress boundary, with all prefix/FP32/Graph/KV gates passing;
otherwise stop promotion. Even if this conservative screen passes, it is not
proof of speedup or a full-generation result. No automatic retry, widening or
promotion occurs. Load3 inputs duplicate Load2's first four inputs.

`python tools/check_embedding_probe.py` runs an actual `_verify_rows` CPU toy
staging/overwrite check plus divergent-row greedy rollback simulations; it
does not validate the model or DCU. Real device validation and the offline
checker remain required.
