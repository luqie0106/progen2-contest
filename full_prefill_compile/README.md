# Full Prefill compile screen

Status: INCOMPLETE: no DCU available in the authoring session. No performance or token claim. Frozen base 60357ffb03bb47741bb5932b8409eb7796d2fd81. This is an opt-in experiment, not the submission entry.

Only B4/L512 with no past uses the candidate. One shared Inductor fullgraph computes LayerNorm and the two MLP Linear operations with gelu_new; a second graph adds attention output, MLP output and residual. Attention, RoPE, mask and KV handling remain eager and inherited. Decode step and graph are inherited unchanged. GELU is expressed in ordinary PyTorch, so FP32 equivalence must be measured; no fallback on errors. Candidate is disabled by default and enabled only by the diagnostic runner. Compilation is lazy and must be warmed before measurement.

On a dedicated BW/HIP DCU, in an existing checkout containing the model weight, run:

```bash
set -euo pipefail
BASE_REPO="$(pwd -P)"
test -f "$BASE_REPO/progen2/checkpoints/progen2-medium/pytorch_model.bin"
git fetch origin exp/full-prefill-compile
EXPERIMENT_DIR="$(dirname "$BASE_REPO")/full-prefill-compile-screen"
test ! -e "$EXPERIMENT_DIR"
git worktree add --detach "$EXPERIMENT_DIR" origin/exp/full-prefill-compile
ln -s "$BASE_REPO/progen2/checkpoints/progen2-medium/pytorch_model.bin" "$EXPERIMENT_DIR/progen2/checkpoints/progen2-medium/pytorch_model.bin"
cd "$EXPERIMENT_DIR"
RESULT_DIR="$BASE_REPO/results/full-prefill-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$(dirname "$RESULT_DIR")"
python3 -u tools/screen_full_prefill.py "$RESULT_DIR" 2>&1 | tee "$RESULT_DIR.console.log"
echo "Result directory: $RESULT_DIR"
echo "Console: $RESULT_DIR.console.log"
```

Use the existing competition environment (vendor PyTorch HIP/Triton, transformers, tokenizer and DTK). Native extension setup and all warmups occur outside measured intervals. No benchmark files are modified. The diagnostic uses one process, one model and A/C/C/A legs of three measured requests each; event timing adds instrumentation overhead. Prefill/decode are device event spans; host_ms covers full generate including output string conversion. Do not add these metrics. It checks complete tokens against public references, validates all Prefill logits and KV against eager (rtol 1e-4, atol 1e-5), requires unchanged Dynamo stats during timing and refuses graph capture during timing. Dynamo stats do not observe every possible compiler entry point. It records a separate profiler trace and counts events classified as kernels; unsupported profiler data makes the result incomplete. Profile counts cover the complete generation, not only Prefill.

Load 4 failure below 3% returns NO_GAIN without other loads. If at least 3%, it runs the remaining three loads once, and requires no load to regress by 1% or more and a lower sum of means. Errors or token/numerical failures yield INCOMPLETE, not NO_GAIN. The second candidate is not implemented or run; it may only be considered after actual first-candidate NO_GAIN and if inexpensive. No integration or main merge is authorized by this experiment.
