# Capacity288 device-effective-length attention

Status **PERFORMANCE_CANDIDATE**, after real gfx936 execution and independent
offline review. See `RESULT_20261103.md`. Independent formal ABBA remains pending. Branch
`exp/cap288-effective-length` starts at latest integration
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`. Default entry remains the existing
long-KV integration. The retained ordinary joined-bias F candidate has its own
branch. This experiment uses the current joined Inductor projection.

The candidate directly reuses `long_kv_attention.kernel.attention`, Tile128,
eight warps, FP32 and disabled FP fusion. Its device position controls the loop
bound while KV addresses/capacity remain fixed. Only capacity288 attention for
frozen eligible public batches changes. The actual long-KV kernel is unchanged.

Run `python -u cap288_effective_length/run.py` on an exclusive gfx936. There is
one candidate. It captures real layer13 inputs during 256-token control decode
for B1/B4/B8, checking those tokens against the corresponding reference prefix.
B4 uses prefix32 and capacity288 for this local shape test. Its official public
loads continue using capacity544/576.

Each batch captures one A/B graph with 100 attention calls, replays the same
graphs at effective lengths 33, 160, 287 and returns to 33. All Q/K/V/mask/position
addresses remain fixed. Twenty event samples per arm and point use A/B/B/A order,
retaining every sample. Raw real inputs, outputs, post-replay outputs and rewind
outputs are saved. Timing is reported per attention call. No Profiler runs.

The frozen numerical gate reuses operator rtol=1e-4 and atol=1e-5, requires finite
FP32 outputs, repeated-output equality, dynamic-length rewind equality and fixed
addresses. Full generation still requires exact reference Tokens.

A batch is locally eligible when the sum of its three per-length median device
times decreases. All nine numerical/Graph points must pass. At least B1 or B8
must be eligible to enter full generation, since only these public loads use
capacity288. Eligible batches are written to `dispatch.json` before Token checks.
The dispatch uses public batch/capacity alone. No content-dependent choice.

LOCAL_PASS automatically enters the existing four-load Token, Graph/KV and
five-request lifecycle worker, then unmodified Benchmark (3 warmups, 5 measured
calls per load). Modified public loads must improve. Unchanged loads must regress
by less than 1%, and the sum of four load means must decrease. This unchanged-load
tolerance is registered before hardware execution. Only a positive A0/B0 screen
enters small A1/B1/B2/A2 confirmation, where both mirrored modified-load pairs
must improve as well. Numerical/incomplete evidence yields INCONCLUSIVE. A failed
performance gate yields NO_GAIN. No retries or automatic integration.

The existing experiment-one cache/identity utility is reused for this experiment's
run-specific storage and immutable runtime hash reuse. Success and exception exits
package raw samples, compiler binaries, identities, logs and exit code under
`/public/home/xdzs2026_b0651/results/`, setting evidence permissions to 777 before
creating the downloadable tar. A failed child prints the end of its stage log.
Run `python cap288_effective_length/check.py <RESULT_DIRECTORY>` for offline checks.

Local checks cover syntax, numerical/performance policy branches, real-input
sampling indices, exact kernel reuse and worker entry routing. Actual HIP
compilation, dynamic device loop behavior, complete Token and diagnostic timings
passed in the recorded DCU run.
After this experiment has a hardware result, proceed to fc_out. The current
fc_out path still initializes output with bias and calls native rocBLAS beta=1.
