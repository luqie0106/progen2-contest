# Decode-only FP32 attention candidate A

Status **NO_GAIN** for candidate A after the real gfx936 run at
`e1fd9f52c00c27d0e7419dc18cd7ae54e27134dc`. Independent CPU review passed all
185 saved numerical/Graph outputs. B1/K33 reduced attention time by 35.357856%,
while B1/K544 increased it by 305.273124% and triggered the frozen local stop.
Full model Tokens, full generation performance and formal ABBA remain NOT_RUN.
The [returned-run review](evidence/KhLHh3/REVIEW.md) records raw samples,
error bounds, Graph coverage and the archive identity.

Base: latest remote integration verified through the GitHub connection on
2026-11-02, `3321e466a48562fc950f95c0ad7b91ebb06f97cc`.
Matched control: `cross_module_gemm/solution.py`, including full-step Graph,
joined QKV/fc_in, joint RoPE, custom GELU and the accepted native fc_out artifact.
`feat/graph-dataflow-fusion@a76e1cf` is a separate experiment, not the current
accepted integration entry; it is not merged or silently used as control.

## Historical failure and the new hypothesis

Reviewed existing evidence at `origin/feat/fp32-flash-attention@7cfa633`:
`reports/fp32-flash-attention/diagnose-result-ip74m3oq.md` and
`prescale-result-rosmp4hn.md`. `ded495f` failed **operator outputs**, before
model Tokens. Its original prefill failure was mainly associated with
post-dot scale placement on the saved tile. The later prescale candidate fixed
that input, but still failed Decode B8/K512/large_logits by one element
(error 6.55949e-5 vs allowed 6.05070e-5). The exact Decode root cause was not
established: tree QK reduction, exp/PV and online merging remained candidates.
No history demonstrates Token or performance acceptance of that kernel.

This implementation is new HIP/C++, not the old Triton prototype: one CTA/head,
serial FP32 QK `fmaf`, full-row shared-memory softmax, normalization before
serial FP32 PV `fmaf`. It retains separately rounded prescaled Q/K operands,
but removes both product/tree QK reduction and online softmax merging. This is
a testable alternate numerical path, not a claim that either change fixes the
historical failure. Standard `expf` is used, with fast math disabled; no reduced
precision, autotuning, input packing/copies or global score tensors.

The scalar last-valid position and visibility mask are device inputs, not
specialized host lengths. Masked K/V are never loaded. Requires finite visible
model inputs and at least one visible key; finite-output gates reject NaN/Inf.
Invalid KV slots are deliberately NaN-poisoned in tests. No host `.item()` or
synchronization occurs inside the kernel wrapper. Prefill is inherited unchanged.
The unoptimized serial FMA/data access pattern and B1 occupancy may be slow;
local negative evidence stops the candidate rather than starting parameter search.

## Frozen gates and scope

- A: the exact 125 historical Decode fixture inputs, original seeds and layouts,
  followed by 36 fixed-capacity/padded-mask cases. Per element
  `abs(error)<=5e-5+5e-5*abs(reference)` and RMS
  `<=1e-5*max(1,RMS(reference))`, against FP32 Math SDPA. Dense output, unchanged
  inputs, finite outputs and bitwise repeatability are required. Raw outputs
  are saved for CPU rechecking. First failure stops. No prefill kernel is changed,
  so the old prefill suite is not repeated or claimed as newly passed.
- Graph: four actual capacities (B1/288, B8/288, B4/544, B4/576), six changing
  lengths/requests each, poisoned invalid KV, stable pointers, repeated replay.
  The same numerical gates apply. For poisoned cases only invalid reference K/V
  are replaced by zeros, because Math PV can propagate `0*NaN`; all visible FP32
  values and the boolean mask are identical. Candidate inputs remain poisoned.
- B: B1/B4/B8, KV33/544, whole Math SDPA versus whole candidate attention.
  Graph replay GPU-event and synchronized wall samples, fixed A/B/B/A order,
  100 replays/sample, all raw samples retained. Stop immediately at a shape
  regression >=1%; mean shape reduction must be positive. One control and one
  candidate B4/K544 call are separately traced only for `cat=kernel` counts,
  after timing; no model Profiler. Actual DRAM traffic is not measured; source
  shows zero extra input copies/global score storage and 5504 bytes shared/CTA.
- C: actual joined-layout inputs in all 27 layers of four two-token requests,
  then all four **full** public Token loads. Each candidate Graph construction
  must execute 108 attention calls (3 warmups+capture) and replay must add none.
  Unchanged prefill-only routing, device progression and established five
  8-token A/B/A lifecycle requests are checked against the control.
- D: unchanged `tools/benchmark_inference.py`, all four loads, warmup=1/repeat=2.
  Reuse the existing dataflow screen rule: any load reduction >=2%, no load
  regression >=1%. Only screen success permits A1/B1/B2/A2, warmup=3/repeat=5:
  every load >=1% mean reduction, both mirrored pairs positive, max(all B)
  <min(all A). Exact Tokens, stable Graph/capture count/KV pointers required
  throughout. No discarded samples, automatic retries, parameter search or merge.

All stage code is prepared, but model integration is executed only after local
numerical/Graph/performance gates pass. Candidate B is not implemented without
an observed long-KV bottleneck. Local timing is not end-to-end gain or official
competition scoring. Final status is PERFORMANCE_CANDIDATE, NO_GAIN,
NUMERICAL_FAILURE, GRAPH_INCOMPATIBLE or NOT_TESTED.

The accepted integration MLP `.so` is explicitly reused by fixed SHA256
`a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10`.
Its default server path is in `tools/decode_attention_common.py`. If moved,
pass `--native-so /absolute/path/to/the/same/file.so`; a mismatch stops, with no
rebuild/fallback or invented identity. The new attention extension is built once
into this run's cache and its loaded path/hash is recorded outside timing.

## Server execution

The branch must already be published. From the shared checkout, fetch without
switching/updating its branch. The script makes a new independent experiment
worktree below `results/`, and stops if the local branch already exists.

```bash
cd /root/progen2-contest
set -euo pipefail
git status
git branch --show-current
git fetch origin integration/fp32-optimized feat/graph-decode-attention
git log -1 --format='%H %s' origin/feat/graph-decode-attention
git cat-file -e origin/feat/graph-decode-attention:graph_decode_attention/kernel.cu
git cat-file -e origin/feat/graph-decode-attention:tools/run_decode_attention_server.sh
git show origin/feat/graph-decode-attention:tools/run_decode_attention_server.sh | bash -s -- --stage all
```

All gates progress without further prompts. The console prints `EXACT_RUN` and
`DOWNLOAD_ARCHIVE` with this session's paths. The outer downloadable `.tar`
contains bootstrap/run logs, exit codes, execution/source/runtime identities,
raw operator outputs, raw Benchmark samples and the offline check. Failed or
interrupted runs are archived as well (SIGKILL cannot execute cleanup). Artifact
paths and new campaign directories are 777 before packing, including tar members;
weight/cache symlinks are not followed when setting permissions. Shared model
assets and other worktrees remain untouched.

To recheck a **specific returned** session without any DCU work:

```bash
cd /the/exact/campaign/worktree
python tools/review_decode_attention.py /the/exact/printed/EXACT_RUN
```

Host checks: `python3 tools/check_decode_attention.py` and Python syntax checks.
These validate the exact routing delta, policy, rejection of incomplete evidence,
and failed-run evidence packaging; they do not simulate or prove hardware results.

API references consulted: [HIP math functions](https://rocmdocs.amd.com/projects/HIP/en/latest/reference/math_api.html),
[PyTorch JIT extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html).
Installed Torch 2.4.1/HIP 6.1.25065 compilation remains a real-server gate.
