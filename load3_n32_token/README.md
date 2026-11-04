# Load3 N32: final-Token exploratory screen

Base: `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`. This new candidate combines the
existing `exp/load3-joined-n32` kernel with the accepted-cache reuse from
`exp/load23-decode-profile` by actual merges. The older N32 operator screen
and its frozen policy are unchanged.

For exactly `(batch, prefix, generated) = (4, 32, 512)`, the opt-in subclass
replaces F168/N64 Joined with the existing N32 kernel. It uses FP32 weights,
activations and accumulation. Other requests restore the original projection;
a route change invalidates the single-step Graph. K16 dispatch restores the
original projection before verification. The ordinary submission entry does
not select this experiment.

`run.py` first executes all four public requests in separate control and
candidate processes; every returned Token must match the existing reference.
It then runs a four-load A1/B1/B2/A2 screen, each process and each load with one
warmup and three full-generation samples. Every measured output must match; Graph capture and
observed compiler backend calls must not occur during timing. Identity records,
the actual accepted native extension, accepted fc_out HSACOs, N32 HSACO,
model assets, raw outputs, samples, logs and exit codes are preserved.
Cache initialization and identity collection occur outside timers. Run does
not change the original benchmark script or timing rules; this exploratory
one-warmup/three-repeat screen is not a four-load formal ABBA or official score.

A positive pooled Load3 mean reduction is `SCREEN_CANDIDATE`; all four loads
and both mirrored comparisons are reported even when mixed. The other paths
are unchanged, so changes on them alone do not establish a benefit from N32.
This is a deliberately permissive
candidate flag, not evidence that a small or noisy gain is stable. A zero or
negative pooled change is `NO_GAIN`. The screen does not compare intermediate
activations for equality; all four complete public outputs are the correctness
gate, not a general proof for unseen inputs. No automatic retry or merge occurs.

Before integration, a positive candidate needs new lifecycle and same-capacity
route tests, full four-load Token and unprofiled same-session performance
measurements, compiler/Graph/KV validation and review of each load independently.
Only a load with measured benefit needs to receive the new path; this screen
itself changes only Load3.

Local `python load3_n32_token/check_routes.py` tests route transitions with CPU
fakes; `python load3_n32_token/check_review.py` tests offline Token rejection and
permissive single-load candidate classification. Neither validates a DCU kernel.
