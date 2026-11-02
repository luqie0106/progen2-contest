# Full-step Graph integration premerge validation

Decision dated 2026-11-02: the user accepts `PERFORMANCE_CANDIDATE` and authorizes
starting integration premerge validation. Final `MERGE_ACCEPT` is **withheld**
until same-round external-v4 comparison, actual-combination correctness and
cross-session repeat evidence have been completed and reviewed. There is no
automatic final sign-off, even when both rounds pass.

## Code identity and actual combination

Latest fetched integration: `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`.
It already contains grouped QKV (`11e27f8`) and joint QK RoPE (`677a2d8`), plus
the previous layout/RoPE/custom-GELU paths. Its actual entry is `qk_joint_rope`;
native MLP block dispatch and full-step Graph are not yet promoted into it.

`exp/full-step-graph-premerge` starts from that exact integration and uses true
two-parent merges of `feat/full-step-decode-graph@d5c8dcc` and the frozen v4
control branch `exp/v4-graph-validation@e60971a`. No cherry-pick/file-copy merge.
The native MLP dispatch bundled with the Graph candidate is therefore part of
the actual combination under test, not assumed to be in the integration control.
The accepted feature branch, its original evidence and integration/main remain
unchanged. Preflight rejects changed existing integration source, altered frozen
candidate/v4 source or missing merge ancestry. A later integration update requires
a new reviewed protocol/base rather than silently changing the control.

| Side | Entry | Meaning |
|---|---|---|
| A | qk_joint_rope | Actual current integration, byte-identical source |
| B | external_v4 | Supplied original v4, SHA256 b9671cf65030d6833f477ebad0862fb6a5a27b82dc1503c7605af5831e884117 |
| C | full_step_graph | Current integration plus frozen native MLP/full-step Graph candidate |

This differs from the accepted feature experiment's A=MLP combination and
B=static eager. Its `20261101-231834` evidence remains valid for that experiment,
but cannot substitute for either of the two new same-round-v4 sessions.

## Frozen protocol and gates

Run two complete rounds, `round01` and `round02`, manually from separate SSH/OS
sessions on the same idle DCU host, without changing code/dependencies between
rounds. They must not overlap. Record launcher PID, parent PID, OS session ID,
host and UTC boundaries. Different process IDs alone are not treated as proof
of session independence. The offline comparison requires different OS session
IDs and identical code, environment, model/tokenizer and native library identity.
Host idle/device-clock independence is not inferred from these identifiers.
Round02 preflight requires the exact finished round01 directory and its passing
candidate result before any hardware worker starts. A failed/inconclusive first
round requires review, not an automatic replacement or a best-of-two selection.

Each round first uses three fresh processes for full public Token generation
(all four loads, 100% required), five no-caller-reset lifecycle requests with
different same-shape contents and B1/B8/B1 switching, and C's 30 joint-RoPE adapter
bit checks. Both B and C must have an actual Graph object and the expected device
counter/position/visible-prefix progression; v4's eager fallback is not accepted.
Outputs of the lifecycle requests must match the current integration control.

Only then run six fresh processes A1 B1 C1 C2 B2 A2. Use the unmodified benchmark,
three warmups/five measured complete requests per load. Input encoding, real
Prefill, Decode and result conversion remain timed. Initialization, generic
resources, prescribed warmup/capture and old-state reset follow project docs;
no current request's Prefill/KV/answers may be precomputed. Validate complete
outputs after the timer, and verify Graph object/KV pointers remain stable from
warmup to measurement; C's capture count must not increase during measurement.

Every load in **each round independently** must have both mirrored C means below
both A/B controls and max(all ten C samples) below min(all ten A samples) and
min(all ten B samples). No outlier removal, pooled acceptance, selective rounds
or automatic retry. Preserve both rounds, including failures. Report per-load
C/A and C/B time reductions/relative score factors, never summed-load scoring.
Actual contest points remain unknown without official per-load field-best times.

The comparison can return `PREMERGE_EVIDENCE_READY_FOR_REVIEW`, always with
`merge_accept: false`. Review must still address the known full-model logit
differences and relevant numerical evidence boundaries before any final decision.
The older single-layer Graph numerical-envelope STOP is not reversed by public
Token agreement here. No profiler/API trace is collected or claimed.

## Server: round01

Run on a new output directory. Stop on checkout/pull/local-check failure; preserve
all local changes and stopped evidence. Do not reset/stash/overwrite to proceed.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch exp/full-step-graph-premerge
git pull --ff-only origin exp/full-step-graph-premerge
git log --graph --oneline -6
ls -lh tools/full_step_premerge.py tools/check_full_step_premerge.py external_v4/solution.py full_step_graph/solution.py
python tools/check_full_step_graph.py --cpu-tensors
python tools/check_full_step_premerge.py

(
set -euo pipefail
RUN_DIR="results/full-step-premerge/round01"
test ! -e "$RUN_DIR"
test ! -e "${RUN_DIR}.log"
mkdir -p "$(dirname "$RUN_DIR")"
python -u tools/full_step_premerge.py run --round round01 --out "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
python tools/full_step_premerge.py review --out "$RUN_DIR" > "${RUN_DIR}.offline-review.json"
cat "${RUN_DIR}.offline-review.json"
)
```

## Server: round02, a separate SSH session

Do not automatically chain round02 to round01, update the branch between rounds
or silently reuse old results. Confirm round01 has finished, open a separate SSH
terminal, then run the second round on the same commit. If either round stops,
preserve the failure and review it before any new authorized experiment.

```bash
cd /root/progen2-contest
git status
git branch --show-current
git log -1 --oneline
ls -lh tools/full_step_premerge.py results/full-step-premerge/round01/finished.json
# Confirm this HEAD equals round01/identity.json before proceeding; no pull here.
(
set -euo pipefail
RUN_DIR="results/full-step-premerge/round02"
test ! -e "$RUN_DIR"
test ! -e "${RUN_DIR}.log"
python -u tools/full_step_premerge.py run --round round02 \
  --first results/full-step-premerge/round01 --out "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
python tools/full_step_premerge.py review --out "$RUN_DIR" > "${RUN_DIR}.offline-review.json"
python tools/full_step_premerge.py compare \
  --first results/full-step-premerge/round01 \
  --second results/full-step-premerge/round02 \
  > results/full-step-premerge/cross-session-review.json
cat results/full-step-premerge/cross-session-review.json
)
```

No hardware run has been performed locally. When returning evidence, retain the
complete directories/logs and exact paths. In Git, commit extracted raw data and
the review only, not compressed archives, per the user's delivery instruction.

Local checks: `tools/check_full_step_premerge.py`, the existing
`tools/check_full_step_graph.py`, Python syntax compilation and `git diff --check`
passed. These are policy/evidence/CPU-mock checks, not hardware validation.
