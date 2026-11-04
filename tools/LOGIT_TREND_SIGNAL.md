# Full-model logit trend: diagnostic only

This tests one fixed hypothesis, without any added model weights, training,
history lookup or skipped target layers. If `z[t]` is the target's 20 allowed
FP32 logits that selected token `y[t]`, the speculative prediction for
`y[t+1]` is `argmax(2*z[t] - z[t-1])`, using the existing allowed-token order
for ties. The fixed repeat-last-token predictor is reported as a comparator.
No reference output is used to construct or tune the hypothesis.

The real full target Graph generates the ordinary Load2/3 outputs. After each
replay the probe copies the 20 logits into a request-local device buffer;
collection adds operations and is not a speed measurement. All rows and all
positions are retained, and full target outputs are compared to public
references only after generation returns. Offline analysis uses the generated
tokens themselves to score one-step predictions and validates that every saved
logit vector reproduces the corresponding generated token.

Each load is run once; this is a target-only signal screen, **not** a real
Draft, a measured Draft cost, a performance candidate or a Benchmark. No
automatic promotion, variant search, thresholds based on public answers, or
reference-driven candidates are performed. Load3 shares its inputs with the
first four Load2 rows, so those counts are not independent samples. Even high
one-step accuracy would require a separate legal end-to-end Draft including
all costs and exact target verification before any performance claim.

`python tools/check_logit_trend.py` validates capture order and causal indexing
on synthetic CPU tensors. It is not real model or DCU validation.
