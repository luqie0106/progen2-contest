# Load1/4 K16 verification cost diagnostic

This branch starts at integration `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`.
It does not change the submission. `run.py` uses the actual submission entry,
normal request-local K16 candidates and public Load1/4 inputs. After an
uninstrumented warmup it instruments each actual verifier call and records its
width plus CUDA-event intervals around the existing Joined projection and Math
SDPA calls in all 27 layers. The actual complete output and the existing
per-row KV/progress diagnostics must match the public reference. B1 fallback
Graph calls are outside verifier intervals; Load4 includes width-1 row calls.

These event intervals are stream intervals, not profiler kernel ownership or
hardware utilization. They include dispatch gaps and instrumentation overhead;
remaining interval includes other work and gaps. Instrumented elapsed times and
fractions are diagnostic and cannot be used as Benchmark or official results.
One request per load describes these inputs, not a distribution across prompts.
The diagnostic does not tune or compare `max-autotune` and does not decide that a
particular operator is faster. Choose any candidate and preregister its paired
screen only after examining the recorded widths and costs. For max-autotune,
measure the actual observed width/shape distribution, compile outside generation
timing and separately check compilation and output stability before promotion.

Run `python -u load14_k16_cost/run.py` on a real gfx936. The process uses the
existing runtime FP32 controls and isolated per-run caches. It stores execution
identity, source and native library hashes, environment, raw per-call intervals,
complete outputs and iteration diagnostics. It packages successful or failed
runs under `/public/home/xdzs2026_b0651/results/`, after setting permissions to
777, and prints exact `RESULT_DIRECTORY` and `EVIDENCE_TAR`. No retry occurs.
Verify the printed directory with `python load14_k16_cost/run.py --check <dir>`.
This does not run full four-load Token or a performance gate.

The full Git status, including untracked files, is recorded in `identity.json`.
Untracked files alone do not stop the diagnostic. Changes to tracked files do
stop it and must be inspected; no files are cleaned, stashed or overwritten.

## Width-17 max-autotune Joined screen

`joined_screen.py` follows the 20261104T093003Z Load1/4 result: actual verifier
width 17 appeared in 16/23 and 3/4 calls. The candidate replaces the Joined
linear only inside width-17 verifier calls for B1/B4; all other widths keep the
existing function. The single-operator screen captures real verifier inputs,
compares the existing and max-autotune functions with full bias/slicing, and
requires finite/allclose FP32 outputs. It runs 20 event samples per position in
A1/B1/B2/A2 order, with each mirrored candidate mean strictly more than 2%
faster for each target shape. This is a screening threshold, not a statement
that lesser signals are zero or negative.

If both shapes pass, one candidate instance must pass all four public complete
outputs and a five-request no-reset lifecycle, with compiler observers unchanged
after warmup. The same instance then runs a complete-generation target-load
screen in A1/B1/B2/A2 order, with 3 warmups and 5 measured requests per load
and position. Each target must improve in both mirrored means and overall. The
screen stops on any gate failure; `STOP_OPERATOR_GATE` and
`STOP_GENERATION_GATE` mean the specified screen did not pass. They are not
proof that no alternative implementation can gain. A positive result is only
a provisional development signal, not a formal four-load ABBA or merge.
Actual load- and position-specific samples, outputs, route diagnostics,
compiler observations, identities and environments are saved in the run.
All stages are predeclared and there is no automatic retry.

Run `python -u load14_k16_cost/joined_screen.py` on a real gfx936. On success
or failure, retrieve the printed `EVIDENCE_TAR`. A successful screen is checked
automatically; use `python load14_k16_cost/joined_screen.py --check <dir>` for
independent offline checking of the same run. No product route is modified.

### Resume after 20261104T094209Z compile stop

The operator gates in that run passed. Before the full-output gate completed,
Load2's first Graph capture increased the compile observer count; the exact
compiler invocation was not saved. `--resume-from <exact prior directory>`
reuses its fixed, hash-checked operator samples and copies its compile caches
into the new run. Before freezing the same compile-count gate, it prewarms the
original Load2/3 routes and checks their complete outputs. It checks prior
source/environment identities, copies and directly loads the prior native
extension after checking its SHA, and repeats the operator numerical check. If
those conditions or the unchanged compile gate fail, the run stops with its
evidence; it does not retime or select new operator samples. Compiled artifacts
remain in the evidence package. Having multiple cached wrappers or binaries is
not itself a failure and does not prove which binary each call loaded.

The actual width-17 screen completed with **STOP_GENERATION_GATE**: both target
loads missed the predeclared full-generation gate. See
`RESULT_JOINED_20261104.md`; the candidate is not integrated.
