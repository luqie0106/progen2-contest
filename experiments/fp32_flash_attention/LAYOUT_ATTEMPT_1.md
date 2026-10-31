# Layout probe attempt 1 — blocked before framework import

**INCOMPLETE**, not a compilation or numerical failure.

## Confirmed

Returned run: `data/fp32-flash-attention/20261031T153611Z-layout-jza_k8j1`.

Archive SHA256: `1223393e77276fb843299be74b03bb5d5910ba74a08a7d9d6f93779c36553c4f`.

All four archived files match the extracted files. The returned probe source matches the committed probe in `bdaf650`. `status.json` records `completed=false`; `run.log` records failure in preflight because `/dev/kfd` or `fuser` was unavailable. The combined condition did not record which component was missing, so that distinction is unknown.

The process snapshot showed no other visible compute workers. `rocm-smi` reported HCU utilization 0.0% and VRAM 0%. Server HEAD remains `11e27f85bf3e64202c0e3772bf19571eae762a28`; the same 12 untracked paths remain. No cleanup or server branch change occurred.

No Torch import, device initialization, RoPE compilation, Attention forward, scale capture or stride observation occurred. No `runtime.json` or `layouts.jsonl` exists. Empty cache directories were created by the probe before preflight and are preserved. No new Attention prototype exists.

## Inferred

The attempted resource gate assumed a standard device-node/tool arrangement that this server does not provide. Its failure does not demonstrate resource competition or a gfx936/Triton limitation. Installing a missing tool or bypassing resource checks is unnecessary.

## Correction / next run

The revised probe uses Python standard-library `/proc/<pid>/fd` enumeration after the existing process-list and zero-utilization checks. It records visible process IDs, device handles, driver-node inventory, blockers and access errors. It rejects GPU device handles and unrecognized character-device handles. Unreadable process information stops the run. Ordinary terminal/null/random devices are accepted; transient process exits/closed handles are recorded or skipped as snapshot races. It no longer requires `fuser` or `/dev/kfd` to exist.

This is evidence about the visible process namespace at the instant checked, not a host-wide exclusive reservation. Hidden host processes and later job arrivals cannot be excluded. No new dependencies, installed-file edits, resource termination, precision changes or integration changes are involved.

The next run still only observes one random-weight integrated Attention instance after successful preflight; compilation and execution of any new FP32 Attention kernel remain gated on completing stage 1. All prior runs and logs remain untouched.

## Unknown

Actual target architecture/property support, exact scale, Q/K/V/output strides and runtime behavior remain pending. No numerical acceptance, microbenchmark or model-level conclusion is supported.

## Local validation of the correction

Python 3.10 syntax passed. Controlled fixtures accepted ordinary device handles and rejected GPU-named handles, unknown character-device handles, permission failures and a missing proc root; process exits were recorded. Preflight fixtures accepted an idle snapshot and rejected compute workers, nonzero utilization, blocked handles and unreadable process information, without importing Torch/Triton. Shell syntax and Git whitespace checks are also required before handoff. Target-server execution remains pending.
