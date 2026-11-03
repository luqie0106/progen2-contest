# Full Prefill compile screen

Status: INCOMPLETE: the first DCU run failed the prefill logits numerical gate; see DCU_SCREEN.md. The GELU cubic multiplication order has since been corrected and the updated candidate awaits DCU verification. No performance claim. Frozen base 60357ffb03bb47741bb5932b8409eb7796d2fd81. This is an opt-in experiment, not the submission entry.

Only B4/L512 with no past uses the candidate. One shared Inductor fullgraph computes LayerNorm and the two MLP Linear operations with gelu_new; a second graph adds attention output, MLP output and residual. Attention, RoPE, mask and KV handling remain eager and inherited. Decode step and graph are inherited unchanged. GELU is expressed in ordinary PyTorch, so FP32 equivalence must be measured; no fallback on errors. Candidate is disabled by default and enabled only by the diagnostic runner. Compilation is lazy and must be warmed before measurement.

On a dedicated BW/HIP DCU, reconnect to a running instance, then execute this in the existing competition environment. Historical runbooks use `/root/progen2-contest`; verify that path on your instance. The subshell keeps failures from terminating the interactive login shell. The worktree path includes a timestamp to avoid colliding with an earlier attempt.

```bash
(
set -euo pipefail
BASE_REPO=/root/progen2-contest
cd "$BASE_REPO" || { echo "Repository missing: $BASE_REPO"; exit 1; }
git rev-parse --show-toplevel
test -f "$BASE_REPO/progen2/checkpoints/progen2-medium/pytorch_model.bin" || {
  echo "Model weight missing under $BASE_REPO"; exit 1;
}
python3 -c 'import torch; print("torch:",torch.__version__,"HIP:",torch.version.hip,"DCU available:",torch.cuda.is_available()); assert torch.version.hip and torch.cuda.is_available()'
git fetch origin exp/full-prefill-compile
# EXPERIMENT_REVISION is printed for the evidence record.
EXPERIMENT_REVISION="$(git rev-parse FETCH_HEAD)"
echo "Experiment revision: $EXPERIMENT_REVISION"
EXPERIMENT_DIR="$(dirname "$BASE_REPO")/full-prefill-compile-screen-$(date +%Y%m%d-%H%M%S)-$$"
git worktree add --detach "$EXPERIMENT_DIR" "$EXPERIMENT_REVISION"
ln -s "$BASE_REPO/progen2/checkpoints/progen2-medium/pytorch_model.bin" "$EXPERIMENT_DIR/progen2/checkpoints/progen2-medium/pytorch_model.bin"
cd "$EXPERIMENT_DIR"
RESULT_DIR="$BASE_REPO/results/full-prefill-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$(dirname "$RESULT_DIR")"
echo "Result directory: $RESULT_DIR"
echo "Console: $RESULT_DIR.console.log"
python3 -u tools/screen_full_prefill.py "$RESULT_DIR" 2>&1 | tee "$RESULT_DIR.console.log"
)
```

Use the existing competition environment (vendor PyTorch HIP/Triton, transformers, tokenizer and DTK). Native extension setup and all warmups occur outside measured intervals. No benchmark files are modified. The candidate matches the frozen GELU cubic operation order; Inductor fusion may still change rounding. During the prefill validation only, per-layer LayerNorm, MLP and residual error summaries are saved in result.json, including when the subsequent logits assertion fails. These diagnostics use additional eager operations and synchronization outside measured intervals. The diagnostic uses one process, one model and A/C/C/A legs of three measured requests each; event timing adds instrumentation overhead. Prefill/decode are device event spans; host_ms covers full generate including output string conversion. Do not add these metrics. After explicit user approval, complete tokens must match public references exactly. Prefill logits and KV values are compared to eager and recorded at the former rtol 1e-4 / atol 1e-5 threshold as diagnostics, not acceptance gates; KV shape, stride and dtype must match. The previous numerical-gate failures remain valid historical records. The screen requires unchanged Dynamo stats during timing and refuses graph capture during timing. Dynamo stats do not observe every possible compiler entry point. It records a separate profiler trace and counts events classified as kernels; unsupported profiler data makes the result incomplete. Profile counts cover the complete generation, not only Prefill.

Load 4 failure below 3% returns NO_GAIN without other loads. If at least 3%, it runs the remaining three loads once, and requires no load to regress by 1% or more and a lower sum of means. Errors, token mismatch or KV layout mismatch yield INCOMPLETE, not NO_GAIN. User-reported long-KV attention Load 3 improvement is a separate, unverified lead and is not implemented in this prefill-only experiment. The second candidate is not implemented or run; it may only be considered after actual first-candidate NO_GAIN and if inexpensive. No integration or main merge is authorized by this experiment.
