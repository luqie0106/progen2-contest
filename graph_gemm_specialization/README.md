# Joined projection FP32 specialization

Status: **NOT_TESTED**. No local DCU, HIP compiler, Torch or Triton runtime.
The local protocol checks do not compile or execute this kernel.

Branch: `feat/graph-gemm-specialization`.
Independent worktree: `/private/tmp/progen2-graph-gemm-specialization`.
Frozen integration/control: `3321e466a48562fc950f95c0ad7b91ebb06f97cc`,
entry `cross_module_gemm/solution.py`. Candidate entry is this directory.

## Existing work and actual paths

Decode per layer: LN -> joined ATen `F.linear` (M,10752,1536), split into
QKV and fc_in, original separate fc_in bias add -> joint RoPE/static KV/math SDPA
-> ATen out_proj (M,1536,1536); original custom GELU -> native fc_out
(M,1536,6144), bias initialized with beta=1. Then `(out + mlp) + residual`.
The inherited static full-step Graph captures these operations. Original prefill
and LM head are unchanged. M is 1, 8, 4, 4 in the four public decode loads.
Prefill M is 32, 256, 128, 2048 respectively.

Already covered: grouped QKV, expanded/joint RoPE, custom GELU, native MLP/block
dispatch and full-step Graph. Joined QKV+fc_in is already integrated; its positive
premerge ABBA at fb7065b reduced full generation by 6.275360%, 4.098986%,
8.803671%, 8.133682% versus the previous full_step_graph entry. This is historical
incremental evidence, not this candidate's result or official score.
Native fc_in is bypassed only in joined decode; native fc_out retains the frozen
M1=10354, M4=8891, M8=9465 plans. The original modules remain for prefill.

Also reviewed:

- `exp/mlp-fp32-gemm-native`, `feat/mlp-block-dispatch`: their runtime code and
  frozen plans are present in integration. No duplicate native plans implemented.
- `codex/fc-out-perf-screen@f291863`: fixed 8880/Python Tunable routing regressed
  its historical B8/8-token window; 8880 remains retired, no repeated search.
- `feat/attention-out-proj-fp32@1b5061e`: historical M1/M4 strict numerical failure;
  M8 used the same kernels and guarded routing failed its cost gate. No repeat.
- `exp/graph-dataflow-premerge@aa391b6` (true merge b47bd3a): adds joint RoPE direct
  K/V stores, retaining joined weights/slices/bias, fc_out and out_proj unchanged.
  The reported confirmation means improve 7.749126%, 5.099934%, 4.597616%,
  4.166381%, but Load 4 fails strict sample separation. Original NO_GO_A decisions
  and accepted premerge exception remain; combination validation is pending in
  that branch's saved state. It is not the integrated control and is not silently
  imported here. This GEMM's input/output contract is compatible; a future
  combined experiment must use a true feature merge and measure that combination.

## One candidate, no search

Only joined projection, M1/M4, N10752, K1536. Four output rows per CTA; K padded
to 2048 with masked zeros. Full-K FP32 multiply/reduction avoids split-K partial
buffers and cross-CTA reduction/atomics. Static batch unrolling reuses one loaded
weight tile across M4. Original FP32 row-major weights are read directly; no
quantization, transpose cache or changed parameter. M8 deliberately keeps ATen.
No dot/MFMA/TF32 operation; FP32 products and tree sums, FP fusion and denormal
flushing disabled. Rounding can differ from rocBLAS, so this is not bitwise
equivalence. The existing local rtol=1e-4/atol=1e-5 comparator is only an operator
screen; complete exact public Tokens are mandatory for model acceptance.

Expected opportunity: low-M weight bandwidth and avoiding GSU/reduction costs.
The current default's actual GSU is unavailable; this is a testable hypothesis,
not a measured attribution. Register pressure/occupancy and slower tree reduction
may erase all gains. No predicted speedup. No Mul/Add, attention, KV, profiler or
global dataflow work is included. Bias/layout remain exactly as in control.

## Frozen execution sequence

1. Reuse accepted native `.so` directly, verify SHA, highest/TF32=false and actual
   Torch 2.4.1/HIP 6.1.25065/gfx936. Hash original weights/config/tokenizer once
   at round start; per-process record actual loaded BLAS/HIP/native identities.
2. New GEMM only: teacher-forced public beginning/middle/end decode inputs in all
   27 layers, B1 and both B4 loads (243 inputs); save inputs and full reference/
   candidate outputs as FP32 bit patterns. Stop on any numerical failure.
3. Capture 27 distinct joined weights per Graph (~1.7 GiB logical weight payload).
   Same fixed inputs for A/B; 3 untimed warmups, A1/B1/B2/A2, five event samples
   per leg, 8 replays/sample. Save all 40 samples; captured-output numerical gate
   too. No profiler. Event span includes original bias, Graph scheduling and any
   replay feed gaps; it is NOT an isolated device kernel duration.
4. Both M1/M4 require >=2% mean reduction, both mirrored legs positive, max(B)<min(A).
   Failure is NO_GAIN; do not try variants, filter samples or retry.
5. Only local winners enter the unchanged original four-load Benchmark, independent
   A/B processes, warmup=1/repeat=2. Full strings equal public references on every
   measured request (4608 tokens per four-load pass); finite final logits, device
   progression and stable Graph/storage are checked outside the existing timer.
   Screen requires one load >=2% and no load regression. Otherwise NO_GAIN.
6. Positive full-model screen is PERFORMANCE_CANDIDATE / ready for formal ABBA.
   Optional `--formal-from` reuses this exact gate/screen rather than rerunning it;
   independent A1/B1/B2/A2, original Benchmark warmup=3/repeat=5. Every load must
   improve >=1%, both mirrored comparisons positive, max(B)<min(A).

Failures stop immediately. Logs, exit codes, source/library identities, complete
raw samples, output strings and any partial tensors are kept and archived as one
`.tar`. Permission helper sets all output members and this round's output parent
to 777 before packaging; archive is 777. SIGKILL/power loss cannot run finalizers.
No integration/main merge. No new Gate on already accepted unchanged kernels.

## Server commands (Bash, exclusive BW window)

The server is operated by the user. After successful push of this branch:

```bash
cd /root/progen2-contest
set -euo pipefail
git status
git branch --show-current
git fetch origin
base=/public/home/xdzs2026_b0651/results
work="$base/graph-gemm-work-$(date +%Y%m%dT%H%M%S)"
git worktree add --detach "$work" origin/feat/graph-gemm-specialization
cd "$work"
git status
git pull --ff-only origin feat/graph-gemm-specialization
git rev-parse HEAD
git merge-base --is-ancestor 3321e466a48562fc950f95c0ad7b91ebb06f97cc HEAD
test -z "$(git status --porcelain)"
ls -lh graph_gemm_specialization/kernel.py tools/graph_gemm_worker.py tools/run_graph_gemm.py
# Only the untracked weights need linking; tracked model code/config stay here.
ln -s /root/progen2-contest/progen2/checkpoints/progen2-medium/pytorch_model.bin \
  progen2/checkpoints/progen2-medium/pytorch_model.bin
ls -lh progen2/checkpoints/progen2-medium/pytorch_model.bin progen2/tokenizer.json
export PROGEN_QK_JOINT_ROPE=1 PROGEN_QKV_GROUPED=1
native=/public/home/xdzs2026_b0651/cross-module-gemm-99daa135/.cache/torch_extensions/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so
ls -lh "$native"
out="$base/graph-gemm-$(date +%Y%m%dT%H%M%S)"
python tools/check_graph_gemm.py
python -u tools/run_graph_gemm.py --native-so "$native" --exclusive-window --out "$out"
# Offline check; use the exact path printed above, never auto-select an old run.
python tools/run_graph_gemm.py --review "$out" > "$out/offline-review.json"
chmod 777 "$out/offline-review.json"
# Include the new offline review in the downloadable archive, without DCU rerun.
python -c 'import sys; from pathlib import Path; sys.path.insert(0,"tools"); from run_graph_gemm import archive_run; archive_run(Path(sys.argv[1]))' "$out"
ls -lh "$out.tar"
```

No reset/stash/overwrite. Stop on failed status/pull/asset checks or competing DCU
work, preserving partial results. The existing accepted `.so` path must still be
available; the launcher deliberately does not rebuild or substitute it.

Only after PERFORMANCE_CANDIDATE and positive offline review:

```bash
formal="$base/graph-gemm-abba-$(date +%Y%m%dT%H%M%S)"
python -u tools/run_graph_gemm.py --native-so "$native" --exclusive-window \
  --formal-from "$out" --out "$formal"
python tools/run_graph_gemm.py --review "$formal"
ls -lh "$formal.tar"
```

## Delivery evidence

Local dependency-free protocol tests and CLI/syntax/whitespace checks pass.
No Torch/Triton import or HIP compilation succeeded in this macOS environment.
Kernel speed, complete candidate Tokens, full-generation speed and ABBA are all
**NOT_TESTED**; no assertion of a local or end-to-end performance improvement.
