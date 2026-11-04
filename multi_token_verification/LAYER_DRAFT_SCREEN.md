# Four-layer Draft screen

`--stage real-layer` screens a request-local autoregressive Draft built from
the first four existing ProGen2 blocks, embedding, final layer norm and LM head.
It introduces no new weights. Each row keeps independent Draft KV and proposes
up to four tokens sequentially. Target verification still decides all output.
Rejected Draft KV is rolled back; subsequent proposals catch up on confirmed
tokens. The target and Draft never share KV.

The synchronized complete-generation timer includes Draft prefill/catch-up,
all FP32 Draft forward calls, token downloads, verification and management.
Graph preparation and the separate warmup are outside the timer, as for the
existing real-history screen. The control is the current integration's single
Graph. The one-control/one-candidate screen is not an ABBA or Benchmark result.
The row-indexed raw iterations and complete outputs are saved in result.json.

Local `python tools/check_layer_draft.py` tests rollback and catch-up with a
deterministic fake model. It does not validate ProGen2 execution or performance.
Real gfx936 execution and the saved offline check remain required.
