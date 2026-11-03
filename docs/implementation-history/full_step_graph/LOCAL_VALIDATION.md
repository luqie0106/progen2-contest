# Local validation

2026-11-01, macOS, Python 3.14.2, no local Torch/HIP/DCU runtime.

- `python3 tools/check_full_step_graph.py`: PASS. Per-load performance policy,
  device-progression evidence, full synthetic session, rejection of measured
  recapture, changed full outputs and file-manifest tampering.
- Dynamic-loader regression: PASS using the actual `public_test.load_solution`
  with a tiny independent module. Reproduces the original cross-class `super()`
  failure, verifies A's real metadata and B/C's installed-parent metadata.
- `python3 tools/check_mlp_block_dispatch.py`: six tests PASS (CPU mocks).
- `python3 tools/check_qk_joint_rope_workflow.py`: ten tests PASS (CPU mocks).
- Python syntax compilation of all new modules/tools: PASS.
- `git diff --check`: PASS.
- Optional `--cpu-tensors` toy forward/lifecycle tests: NOT_RUN locally because
  Torch is absent. A temporary dependency download was stopped due to slow
  transfer; no project/server dependencies were changed. Server instructions
  include these tests using its already-installed Torch.
- Real adapter Kernel bit checks, native MLP capture, full model Tokens,
  no-reset lifecycle, Graph replay and ABCCBA: NOT_RUN; require the DCU server.

No numerical/performance acceptance or integration/main merge is claimed.

Server session `20261101-231258` stopped in tokens-A's identity audit with
`super(type, obj)` before generation. It is INCONCLUSIVE, not a numerical
failure. The worker had called the canonical CurrentCombination property on a
different class dynamically loaded by public_test. A now uses its own property;
B/C retain parent metadata only for auditing their installed model modules.
Inference/capture/timing code is unchanged. Preserve that session and use a new
directory for validation after this fix.
