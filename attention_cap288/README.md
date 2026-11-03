# Capacity-288 decode attention experiment

Control: integration commit `4e0200a979a5aa45633d5a60180628e131ace8eb`, entry `graph_dataflow_compiled_tail`. The candidate keeps that combined dataflow/compiled-tail implementation and selects the unchanged kernel from `95cf2adf5407a4aaa3a8b404dc20dfbad5bbc6ad` only for physical KV capacity 288; all other capacities use the original math SDPA. Selection happens before graph capture and does not execute during replay. Prefill is inherited unchanged.

Run only after the current ABBA has finished and the BW DCU is exclusively available. In this checkout, with the normal model weights available:

```sh
python -u attention_cap288/run_screen.py --out /root/cap288-screen-results
```

Choose a new output directory; existing results are never overwritten. The runner first executes independent control and candidate full-token and five-request lifecycle gates, validates public reference outputs and control/candidate equality, observes attention route calls during capture, checks graph/KV state and finite final logits/KV, and stops before timing on failure. It then runs the existing benchmark unchanged in A1/B1/B2/A2 order, warmup=3/repeat=5. It stores process logs, public outputs, capture observations, diagnostics, all timing samples, identity and policy in the output directory. No profiler or automatic merge is used. Capture call counts are Python launch-site observations over three warmups and capture, not GPU kernel traces. Finite checks cover final logits and KV, not every transient activation.

Frozen decision: at least one of loads 1/2 must improve by 2% or more, every load must regress by less than 1%, and the sum of four means must decrease; all token and graph gates must pass. A positive result is only a candidate for a user-directed formal ABBA. A failure to execute is `BLOCKED`, not a performance result.
