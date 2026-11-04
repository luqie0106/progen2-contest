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
