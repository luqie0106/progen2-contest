# A-rope-direct-kv: premerge authorized with recorded performance exception

Status: READY_FOR_DCU_PREMERGE. Not PREMERGE_VALIDATION_PASS and not merged into
integration/main. User explicitly accepted proceeding despite Load 4 sample overlap
on 2026-11-02. No further independent ABBA or Kernel Gate is requested.

Feature: `feat/graph-dataflow-fusion@a76e1cff79968995874e52dbd59d2e62ff324ffc`.
Latest fetched integration/control: `3321e466a48562fc950f95c0ad7b91ebb06f97cc`,
entry `cross_module_gemm/solution.py`.
Premerge branch: `exp/graph-dataflow-premerge`.
True merge: `b47bd3abe868b6aa26487f5e784537ca25aff08b`, parents are the above
integration and feature commits. All inference sources are unchanged from the
feature; only launch/check/report files are added after this merge.
Candidate execution entry: `graph_dataflow_fusion/solution.py`.

## Original evidence and decision

The two JSON files beside this report preserve the reviews and raw timings pasted
by the user. These are not independently downloaded full server archives.

| Load | Original ABBA reduction | Confirmation reduction | Confirmation strict result |
| --- | ---: | ---: | --- |
| 1: B1/P32/G256 | 5.992610% | 7.749126% | PASS |
| 2: B8/P32/G256 | 3.554287% | 5.099934% | PASS |
| 3: B4/P32/G512 | 4.028308% | 4.597616% | PASS |
| 4: B4/P512/G64 | 2.731916% | 4.166381% | sample separation FAIL |

Both original decisions remain NO_GO_A under the frozen formal rule. The original
run failed separation on Loads 1 and 4. The confirmation failed only on Load 4;
each load's average reduction and both mirrored pairs were positive.
For confirmation Load 4, max(B)=0.637924889103 s, min(A)=0.636097585084 s,
a 1.827304 ms overlap. This is a strict separation failure and a regression/stability
risk to track, not an observed mean regression: its measured mean still improved
4.166381%. No samples were filtered and no rule was retroactively changed.
The user authorizes premerge as an engineering exception; this does not relabel
independent ABBA as a formal pass. Do not repeat until a favorable sample appears.

Keep Load 4 separately visible in subsequent reports. It has long prefill and only
64 generated tokens; this decode-only change may contribute less to its total time.
Future load-specific optimization/enablement must use new measurements and retain
all four Token/Graph checks and regression results. No selective routing is enabled
in this candidate. Do not hide Load 4 or sum gains from different experiments.

Server archives (persistent):
- Original: `/public/home/xdzs2026_b0651/results/graph-dataflow-20261102T205112.tar.gz`
- Confirmation: `/public/home/xdzs2026_b0651/results/graph-dataflow-confirm-20261102T210611.tar.gz`
- Gate: `/public/home/xdzs2026_b0651/results/graph-dataflow-20261102T204301/gate`

## Full Token evidence and reuse

The passed gate's `graph_dataflow_worker.py` generates each public load using
`case['new_tokens']` and fails unless the complete output list equals
`case['reference_outputs']`. This covers all 4608 generated tokens across four
loads (256+2048+2048+256), not just the first token or a consistency threshold.
It also compares alternate-request/repeat outputs for request independence.
`observe()` stores the full output strings and Graph diagnostics in `requests.json`.
Benchmark independently fails any measured run whose exact_match is false.
The user's reported passed gate and completed ABBA reviews are consistent with
these checks. The local Mac has not directly read the server requests.json.

The premerge launcher reads that existing file once offline via
`check_graph_dataflow.py --requests`, verifies all four full outputs and Graph
progression, and saves `existing-token-check.log`. No Kernel or Token inference is
repeated for this reuse confirmation. The archived old gate and SHA mapping remain
available. Execution SHA/path changes alone do not invalidate unchanged inference.

## Combination validation to run

`run_graph_dataflow.py --premerge --reuse-gate <old gate> --out <new directory>`:
reuse existing numerical gate and actual native-library/extension identity; offline
confirm existing full outputs; then run control and combined candidate once each
through unchanged full generate Benchmark (four loads, warmup=1, repeat=2).
Every measured request requires exact full Token equality, finite logits, correct
Graph progression and stable replay storage. No timing-interval compilation is
permitted. All observer I/O and device-state checks occur outside the timer.

Combination screening keeps the already defined engineering thresholds: at least
one load reduction >=2%, no load regression >=1%. It is not another independent
formal ABBA. Emit PREMERGE_VALIDATION_PASS only when this combination check passes;
otherwise stop and retain per-load raw timings. Necessary logs, old gate, identity,
raw benchmark results and exit codes are archived in the exact new output directory
plus `.tar.gz` under `/public/home/xdzs2026_b0651/results/`.

No server combination result exists yet. No integration/main merge is performed.
