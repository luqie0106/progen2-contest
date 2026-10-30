# Attention Core experiment

服务器实测结论及后续精度实验、算子重写计划见 [ROADMAP.md](ROADMAP.md)。

This repository-local submission reuses `baseline.solution.Solution` for FP32
loading, tokenization, greedy generation and dynamic KV handling. Run it with
`--submission attention_core`; `--submission baseline` never loads this patch.
No changes are made to the reference model source, evaluator, profiler or timing.

## Source audit

In `progen2/models/progen/modeling_progen.py`, `ProGenAttention.forward` projects
`[B,L,E]` to `[B,L,3E]`, reshapes to `[B,L,8,3E/8]`, and splits **Q,V,K** in
each group (not globally Q,K,V). `_split_heads` yields `[B,L,H,D]`, then permute
yields `[B,H,L,D]`. Flattening the separated projection groups can materialize
copies; permute itself is a view. RoPE creates multiply/add/stack and cat work;
KV concatenates K/V along length on decode. Those operations remain unchanged.
`_merge_heads` permutes, makes contiguous and flattens the output; it also remains
unchanged. No profiler `cat/copy_/mul/add` total is attributed to Core by name.

Upstream Core casts Q/K to FP32, computes QK transpose, divides by an FP32-rounded
sqrt(D), replaces future scores with -1e9, adds an optional additive mask, runs
FP32 Softmax, casts probabilities to V dtype, applies dropout/head mask, then
multiplies by V. The competition loader uses FP32/eval and passes no masks.
Prefill has Q length = K length; subsequent greedy calls have Q length 1 and
K length = previous cache length + 1. Cached multi-token chunks use the bottom
rows of the causal buffer, rather than an upper-left triangular mask.

The patch changes only `_attn` on the existing instances; module types, names,
projection modules, RoPE and KV tensors stay intact. SDPA receives FP32 tensors by
default, zero dropout and an explicit reciprocal of the upstream rounded scale.
`PROGEN_ATTN_DTYPE=fp16|bf16` instead casts Q/K/V immediately before the call and
casts the output back to FP32; that is the only dtype change and it is off by
default. Square prefill uses `is_causal=True`; one-token decode uses no mask and
`is_causal=False`; cached chunks use the original bottom-right boolean slice.
Otherwise there are no added casts, layout conversions or backend context
switches per layer in the default native configuration.

SDPA uses -inf for blocked scores versus upstream -1e9. For ordinary finite model
scores, blocked probabilities underflow to zero in both, but this is not a claim
of bitwise equality for arbitrary scores or degenerate masked rows. Extra
additive/head masks, training, a non-FP32 model and attention-weight outputs are
explicitly unsupported in this experiment. Use the original control for those
APIs. This boundary does not affect the existing competition generate path.
SDPA can change rounding/reduction order; full server generation consistency
must pass the existing rules before adoption.

## Configurations

Set variables before starting each process (read at Solution construction):

| Variable | Values | Behavior |
| --- | --- | --- |
| `PROGEN_ATTENTION_BACKEND` | `original` | Untouched upstream control |
| | `sdpa-auto` (default) | PyTorch dispatcher using its current backend flags |
| | `sdpa-math` | Only Math enabled during generate |
| | `sdpa-flash` | Only Flash enabled during generate; failure propagates |
| `PROGEN_QKV_LAYOUT` | `native` (default) | Pass existing strides directly |
| | `contiguous` | Explicit Q/K/V contiguous ablation immediately before SDPA |
| `PROGEN_ATTN_DTYPE` | `fp32` (default) | Q/K/V reach SDPA unchanged |
| | `fp16` | Cast Q/K/V to FP16 before SDPA; output cast back to FP32 |
| | `bf16` | Cast Q/K/V to BF16 before SDPA; output cast back to FP32 |

There is no automatic retry, dtype reduction or backend fallback in forced
configurations. Auto can select Math; its name does not prove fused execution.
Read actual SDPA operators/device activity in the profile. Flash availability
for the supplied HIP build, DCU, FP32 and these strides is **unknown**; on the
current gfx936 image FP32 Flash is rejected, while FP16 and BF16 dispatch and run
fused `flash_fwd_kernel` / `flash_fwd_splitkv_kernel`, yet their generation
consistency did not pass. The measured numbers are in ROADMAP.md. A rejected
Flash-only run is a capability result, not a performance result. Backend flags
are scoped to a whole generate request and restored on exit/error.

PyTorch 2.4.1 references:
[SDPA contract](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/nn/functional.py),
[backend selection](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/nn/attention/__init__.py).
Upstream contracts do not establish support in the vendor build.

## Lightweight numerical check

```bash
python tools/check_attention_core.py
# Same tiny check on the actual DCU, before full generation tests:
python tools/check_attention_core.py --device cuda:0 --backend math
python tools/check_attention_core.py --device cuda:0 --backend auto
```

The check extracts the actual upstream Attention/RoPE class definitions via AST
without importing Transformers or weights, compares FP32 outputs for square
prefill, single-token decode, cached chunks and both layout settings, and requires
bitwise identical K/V tensors. Its allclose tolerances are only tensor-level
diagnostics, never a replacement for the evaluator's sequence consistency rules.
It uses medium's actual width/head/rotary dimensions with short sequences, and
does not measure performance. A separate Flash probe is optional:
`python tools/check_attention_core.py --device cuda:0 --backend flash`.

## Server procedure

Run manually in the existing HIP environment. Stop if status shows work that
would conflict with switching/pulling; do not reset, stash automatically or merge
other branches. Run the following commands in the same shell:

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
# If already present locally, this keeps the local branch and its commits.
# Otherwise Git creates it from the unique origin/feat/attention-core branch.
git switch feat/attention-core
git pull --ff-only origin feat/attention-core
git status
git log -1 --oneline
ls -lh attention_core/solution.py attention_core/core.py tools/check_attention_core.py \
  tools/benchmark_inference.py tools/profile_inference.py tools/check_profile_accounting.py

python -c 'import torch; print("torch", torch.__version__, "HIP", torch.version.hip); print(torch.cuda.get_device_name(0))'
python tools/check_attention_core.py --device cuda:0 --backend math
python tools/check_attention_core.py --device cuda:0 --backend auto

# Fresh root: every glob below can only refer to this round's files.
run_root=$(mktemp -d "$PWD/data/attention-core.XXXXXX")
echo "$run_root"
PROGEN_QKV_LAYOUT=native python tools/benchmark_inference.py \
  --submission baseline --warmup 3 --repeat 5 --output-root "$run_root/bench/baseline"
for mode in original sdpa-math sdpa-auto; do
  PROGEN_ATTENTION_BACKEND="$mode" PROGEN_QKV_LAYOUT=native \
    python tools/benchmark_inference.py --submission attention_core \
    --warmup 3 --repeat 5 --output-root "$run_root/bench/$mode" || break
done

for mode in original sdpa-math sdpa-auto; do
  PROGEN_ATTENTION_BACKEND="$mode" PROGEN_QKV_LAYOUT=native \
    python -u tools/profile_inference.py --submission attention_core \
    --load load1_b1_l32_g256 --profile-tokens 8 --activities cpu+cuda \
    --module-scopes --module-report --module-expand transformer.h.0.attn \
    --module-top 12 --output-root "$run_root/profiles/$mode" || break
  for metadata in "$run_root/profiles/$mode"/*/metadata.json; do
    python tools/check_profile_accounting.py "$(dirname "$metadata")" || break
  done
done
```

`transformer.h.0.attn` is constructed by `ProGenForCausalLM.transformer`,
`ProGenModel.h` and `ProGenBlock.attn`, and the profiler accepts exact paths from
`solution.model.named_modules()`. The patch preserves those names and types.

Optional independent experiments, after inspecting the primary results:

```bash
# Flash-only capability check. Stop here if unavailable; never cast to FP16.
python tools/check_attention_core.py --device cuda:0 --backend flash
# Only if the preceding check passes:
PROGEN_ATTENTION_BACKEND=sdpa-flash PROGEN_QKV_LAYOUT=native \
  python tools/benchmark_inference.py --submission attention_core \
  --warmup 3 --repeat 5 --output-root "$run_root/bench/sdpa-flash"

# One-variable layout ablation relative to sdpa-auto/native above:
PROGEN_ATTENTION_BACKEND=sdpa-auto PROGEN_QKV_LAYOUT=contiguous \
  python tools/benchmark_inference.py --submission attention_core \
  --warmup 3 --repeat 5 --output-root "$run_root/bench/sdpa-auto-contiguous"
```

Send the exact current run directory, logs, benchmark JSON and profile outputs.
Compare every load/repetition and existing consistency results. The short profile
contains prefill and is diagnostic only. Offline accounting checks only captured
data conservation, not complete attribution or correctness.

Expected evidence, not promised improvements: SDPA entry operators should appear;
Math may retain bmm/softmax and additional copies, whereas a supported fused
backend may absorb QK/scale/mask/softmax/AV. RoPE, KV cat, projections and output
merge remain, so whole-module mul/add/cat/copy counts need not fall. Contiguous
can add copies and regress. Compare CPU launch/scheduling work and full repeated
Benchmark time as well as device activity duration; do not sum nested totals.

Other RoPE/KV work can keep the `[B,H,L,D]` Core boundary and existing cache tuple
contract. This branch neither merges that work nor changes its allocation,
concatenation, update, rotation or positional-cache behavior.

## Local validation record (2026-10-28)

In the user's conda `fusion` environment (Torch 2.1.2, CPU only): Math and Auto
both passed 36 short Attention forwards with both layouts, and bitwise K/V parity.
Maximum output absolute errors versus upstream were respectively 3.87430191e-7
and 5.36441803e-7. The checker uses the older equivalent backend-selection API on
Torch 2.1; the submission's forced modes target the supplied server Torch 2.4 API.
The real `public_test.load_solution` reached original and SDPA entrypoints in a
smoke check with only model loading mocked. Syntax checks and all 51 existing
Profiler/module/hierarchy checks passed. No full-model generation, GPU benchmark,
Flash support, real profiler capture or offline DCU accounting was validated
locally. Server numerical checks, every full workload's consistency and repeated
Benchmark results remain required.
