# Previous-prediction Draft: bounded probe

This is a small Jacobi-style experiment, not the full Lookahead Decoding
algorithm. Each row proposes up to four tokens from its previous target-model
verification outputs; the most recently confirmed token fills any remaining
positions. No reference, future target token, trained Draft, extra model weights
or other request is used as a candidate source. Each target prediction is
verified again before it can be committed. Guesses and row state are local to
one generate call.

`--stage jacobi-probe` runs at most 16 verification rounds per Load2/3.
Graph preparation and warmup are outside the timer. The timed region includes
target prefill, proposal construction, complete FP32 verification, transfers,
row compaction, and state management. It saves every iteration and the generated
prefix and checks the prefix against the reference only after generation.
The separately recorded single-Graph control generates the full workload;
its time is **not** directly comparable to the candidate's partial time.
This probe is neither complete-generation performance nor a Benchmark or ABBA.
No automatic promotion or retry is performed.

`python tools/check_jacobi_draft.py` checks the causal update and exact greedy
outputs with independent fake rows. This CPU simulation does not establish
DCU correctness or performance. Real hardware and offline checking remain needed.
The reference Lookahead Decoding work motivates the trajectory idea, but uses
additional branches and a candidate pool absent from this probe:
https://arxiv.org/abs/2402.02057
