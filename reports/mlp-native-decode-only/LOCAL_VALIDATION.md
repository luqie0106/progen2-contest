# Local validation

2026-11-01, macOS, Python 3; no installed torch, no HIP/DCU.

- `python3 tools/check_mlp_decode_investigate.py`: 2 tests PASS.
- `python3 tools/check_mlp_native.py`: 14 tests, 11 PASS / 3 skipped; CPU/static checks only.
- `python3 -m py_compile tools/mlp_decode_investigate.py tools/check_mlp_decode_investigate.py`: PASS.
- `git diff --check`: PASS before commit.
- Actual Phase 1 startup attempts: `local/`, `local-final/`; both BLOCKED at torch import. No GPU output or timings produced.
- `REPORT.md` generated from `local-final/state.json`, not a claimed hardware report.
- New candidate is not implemented/installed because Phase 1 has not cleared risk. Frozen downstream configuration is specification only, not executable Phase 2–5 validation.

No claim of numerical failure, determinism, Gate2 passage, token equality, benchmark speedup or merge readiness is supported by this local validation.
