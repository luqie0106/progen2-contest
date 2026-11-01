# Local validation

2026-11-01, macOS, Python 3.14.2, no local Torch/HIP/DCU runtime.

- `python3 tools/check_full_step_graph.py`: PASS. Per-load performance policy,
  device-progression evidence, full synthetic session, rejection of measured
  recapture, changed full outputs and file-manifest tampering.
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
