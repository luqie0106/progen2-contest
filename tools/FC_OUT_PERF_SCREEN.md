# fc_out fixed-8880 performance screen

This independent branch starts at P0 commit `a61cbe7`. Existing isolation and
precision tools remain unchanged. It screens **performance first** using the
already passed `model-all-check.Sp0NZ4` evidence. It never runs 256 tokens,
other workloads, candidate search, a Profiler, new precision tolerances or
an automatic follow-on experiment.

## One experiment, separate model/native audit and measurement processes

1. **Untimed route audit.** Reuse the existing P0 log review offline. Load the
   saved real layer-0 activation, checkpoint weight and bias; one real Default
   call initializes the model-audit process's Tunable validators. Adopt the same
   private LF table for 8880. Run A/B/C once each at B8/8 tokens. A second audit
   process runs only the native SGEMM/fixed-gemm_ex pair, without a Torch GEMM or
   model load. Native logs must match pointers, FP32, T/N,
   m/n/k=1536/8/6144, LD, alpha=beta=1, C=D and atomics_allowed. For 27 layers,
   expected M8 calls are 568 in `audit/` and 2 in `native_audit/`, totaling 570,
   including 190 fixed requests. Model audit has Hooks; both audits have separate
   BLAS logs and produce **no performance measurement**. No synthetic
   inputs or replay of the earlier synthetic/isolation probes are used.
2. **Measurement process.** BLAS logging is explicitly off. No audit Hooks,
   logits capture, tensor snapshots or CUDA events run in the model timing
   path. All comparisons share one process, checkpoint, input, device,
   precision policy, private table and warm state. Three variants are used:
   - A: original unwrapped baseline forwards, Tunable disabled.
   - B: only actual `ProGenMLP.fc_out` M8 decode scopes enable Tunable, fixed
     8880; all prefill/other modules remain Default.
   - C: the exact same wrapper/checks/two setter calls as B, with Default
     disabled scopes. This is an overhead control, not another candidate.

The model is the original FP32 baseline; it is not the optimized integration
entry. All original forwards are restored on exit. The layer-0 checkpoint
weight and bias are compared bitwise with the saved real capture outside
timing. No global precision or BLAS preference is changed. No compilation or
dependency installation is required.

The target environment preloads `/usr/lib/x86_64-linux-gnu/libffi.so.8`.
This specific system FFI runtime is preserved, not unset. All processes record
its original environment value, resolved loaded path and SHA256; the offline
summary requires the same preload identity in audit and measurement. An empty
preload is also supported. Other/additional preloads or explicit profiler/tool
injection variables stop the run and report their values. The earlier
`screen.NxuQxj` stopped before inference because the initial blanket guard
incorrectly rejected this system runtime; its measurement phase never started
and provides no performance evidence.

`screen.MUH1Qc` completed audit computation but its final shared trace retained
only the two native calls after private-handle initialization; the model log
was lost and timing correctly remained blocked. The two audits now use separate
processes/files so native logger reopening cannot overwrite model evidence.
Review still requires all 568 model calls and both native calls; missing logs
are never treated as passing or replaced by the Python expected-call list.

## Measurements and boundaries

Defaults are fixed in advance: **12 blocks**, 16 micro-operations per leg and
three model warmups per variant. Nothing retries or increases these counts
based on the observed result.

### Real-input native GEMM ABBA

The private handle uses the same Torch stream, host scalars and atomics mode
for both APIs. A uses `rocblas_sgemm`; B uses `rocblas_gemm_ex` with FP32
input/output/compute, `algo=solution_index,index=8880,flags_none`. Both use the
same real activation and weight addresses, same preallocated C=D output, and
identical broadcast-bias reset **before every call**. Input/weight upload is
outside steady-state timing and reported separately.

Each native leg averages 16 operations. CUDA/HIP event pairs separately bracket
bias reset and GEMM. CPU timers separately observe bias submission and native
API submission. The instrumented batch wall time is retained too. Event objects
are initialized before sampling and reused after synchronization.

`gemm_event_us` is a **device stream bracket**, which may include host launch
gaps. It is not a sum of pure kernel durations. The micro wall time includes
event/timer instrumentation. CPU submission, device brackets and wall time
overlap: **do not add them or subtract one from another to invent overhead**.
This hot, single-layer-weight microbenchmark is not a model-wide speed estimate.
The Python ctypes calls also marshal different arities (14 SGEMM arguments vs
24 gemm_ex arguments). Native API submission therefore includes unequal FFI
work, which may also contribute to event-bracket host gaps. Do not interpret
its difference as pure library or GPU-kernel cost. A common compiled entry
would be needed to remove that confound if a later native-only study is justified.

### Routing and preparation

On the same saved input, paired Linear A/B and A/C measurements separately
record host-call submission elapsed time and whole-Linear device-event spans.
The host span includes Python/ATen routing, allocation/bias setup, and native
API submission, with possible blocking; B-A is their combined difference,
not a direct measurement of only Tunable lookup. A/C isolates the matched
wrapper/disabled-setter path while retaining the same Default computation.

Also report isolated two-setter CPU elapsed samples (`enable(true/false)` or
`enable(false/false)`), native bias reset device/API submission times, and
one-off capture read/check, H2D and model load times. The model A/C control
estimates whole-wrapper overhead under the real workload. It is not an additive
decomposition of A/B end-to-end time, and negative/noisy estimates stay signed.

### Model end-to-end ABBA, B8 / 8 tokens

For each block, run `A B B A`, then the control `A C C A`. This gives **96 timed
8-token generations**, plus nine fixed warmups. Original public
`generate(prefixes, max_new_tokens)` is used without modifications. Reset and
forward swapping happen outside timing. Synchronize before the interval, time
`generate()` plus completion synchronization, then validate the returned
64 letters outside timing. Encoding, input preparation, prefill, seven decode
steps, KV allocation, greedy selection and final CPU conversion remain in the
end-to-end interval. No device events/Hooks are present there.

Every warmup and measured output must exactly match the public reference's
first eight letters for all eight samples; a mismatch invalidates this screen.
This retains the existing short-window standard and does not grant full
numerical acceptance. Full 256-token/four-load checks remain suspended.

## Predeclared decision

The report retains every sample. For each block, saving is mean(A outer legs)
minus mean(B inner legs). It reports raw mean/median/min/max/p95/stdev/CV,
paired percentages, winning blocks and first/second-half mean savings. The
95% descriptive bootstrap interval resamples whole blocks with a fixed seed
(5,000 draws); it assumes independent blocks and is not an official benchmark
confidence guarantee. CV uses stdev / abs(mean); near-zero savings can have
large/undefined CV.

**Stable positive end-to-end gain** requires all of:

- bootstrap lower bound of mean paired end-to-end saving > 0;
- at least 75% of blocks have positive saving;
- first-half and second-half mean savings are both positive.

Only the model A/B result decides. Native or Linear micro wins cannot override
a non-positive/unstable end-to-end result:

- `stop_this_direction`: no stable positive end-to-end gain; stop this fixed
  8880 direction and do not expand precision validation.
- `plan_full_numerical_acceptance`: stable positive end-to-end gain; next plan
  full 256-token and four-load acceptance, without running it automatically.
- Failed/incomplete audit, API error, nonfinite output, token mismatch or
  incomplete ABBA block: **invalid experiment**, no benefit conclusion.

This measures within-run stability. Clocks/temperature are not fixed, no device
telemetry utility is assumed, and concurrent external device load is not ruled
out. Block order, variance and trend are retained for interpretation. Kernel
identity/library-internal fallback, optimized-integration behavior and all
other shapes remain outside the claim.

## Server run

First use of the new branch (if it already exists locally, use
`git switch codex/fc-out-perf-screen` instead of the tracking switch):

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin codex/fc-out-perf-screen
git switch --track origin/codex/fc-out-perf-screen
git pull --ff-only origin codex/fc-out-perf-screen
git rev-parse --short HEAD
ls -lh tools/fc_out_perf_screen.py tools/fc_out_perf_native.py tools/run_fc_out_perf_screen.sh
python -B tools/check_fc_out_perf_screen.py
bash -n tools/run_fc_out_perf_screen.sh
bash tools/run_fc_out_perf_screen.sh data/fc-out-p0/model-all-check.Sp0NZ4
```

Do not reset, auto-stash or force a switch/pull. The runner enforces the isolated
branch and unchanged runtime/P0 files. It prints the exact new `data/fc-out-perf/
screen.*` directory. Audit/measurement logs are separate under that directory;
there is no lookup of a possibly old "latest" result.

The runner automatically performs the offline summary/recheck on **that same
directory**. Return the complete printed directory, including `REPORT.md`,
`summary.json`, all three worker results and both audit native logs. A later offline
recheck uses no Torch/HIP inference:

```bash
python -B tools/fc_out_perf_screen.py --run /exact/printed/screen.directory --summarize
```

Local validation uses CPU-only simulated clocks, APIs, modules and result data.
It does not measure DCU performance.
