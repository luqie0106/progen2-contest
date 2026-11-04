# Load2/3 attention tile64 fixed A/B screen

Base: `integration/fp32-optimized@48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`.
The accepted cache helper from `exp/load23-decode-profile` is included by a real
merge. No existing implementation or `submission/solution.py` is modified.

Load2 and Load3 currently use `long_kv_attention.kernel.attention` with a
128-position tile. This opt-in candidate uses the same kernel and FP32 online
softmax with a fixed tile size of 64 for the exact Load2/3 requests. The control
calls the same existing kernel with tile128 through a small wrapper that records
its actual compiled binary. Both arms use the integration split-K4 fc_out; the
separate positive split-K8 candidate is not presumed integrated. No target
runtime dispatch depends on token values. Load1/4 retain the existing K16 path.
A route change invalidates the single-step Graph.

A smaller tile might reduce masked work at some positions but increases the
number of loop iterations; neither hardware utilization nor performance is
inferred. Historical tile128 acceptance was versus math SDPA, not a measured
end-to-end tile64 versus tile128 comparison. This is one fixed hypothesis, not
an automatic search or retry of a failed candidate.

## Fixed A/B screen (no ABBA)

Run `tokens-A`, `tokens-B`, `A`, `B` in separate sequential processes. Each
Token phase checks all four complete public outputs; each timing phase uses one
warmup and three measured full generations per load. Each measured output must
match the existing reference. The same reset and synchronization boundary as the
benchmark is used. No intermediate-tensor bitwise equality is required.

Either changed load with a positive mean reduction is recorded as a
`SCREEN_CANDIDATE`; changes to unchanged loads do not count as candidate gains.
Fixed A-before-B order leaves drift and noise uncontrolled. Positive samples are
only exploratory signals, not proof of stable performance, integration approval,
or official score. If neither modified load improves, retain `NO_GAIN` and stop
this fixed candidate; do not select samples, retry or merge automatically.

Both arms verify the accepted B4/B8 split-K4 HSACOs and the accepted native and
runtime identity. Actual tile64/tile128 compiled HSACO artifacts and hashes are
saved and verified offline, rather than assuming new JIT hashes indicate an
algorithm change. Output, route, Graph/KV progression, no capture in timed
requests and observed Inductor backend calls are recorded. Compilation observers
cover Inductor backend calls, not every possible compiler. Full lifecycle,
same-capacity switching, independent final-Token and hardware performance
validation of any later selected entry remain necessary before integration.

Local checks: `python load23_attention_tile64/check_routes.py` tests request and
same-capacity switching with CPU fakes; `python
load23_attention_tile64/check_review.py` tests Token and independent per-load
classification on synthetic evidence. Neither executes a DCU kernel or Graph.
