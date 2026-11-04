# 2026-11-04 positive per-load candidates

Branch created from `integration/fp32-optimized@48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`
and genuinely merged `exp/fc-out-splitk8-token@7a71ee7a9601921a9d69f67cfa081d086c6637d9`.
The earlier accepted split-K4 Load2/3 integration improvement is already in that
base; it is not a second new candidate on this branch. No integration or main
entry is changed here.

## Candidates

| Load | Candidate | Exploratory pooled reduction | Mirrored reductions | State |
|---|---|---:|---|---|
| Load2 B8/L32/G256 | FP32 fc_out split-K8 | 4.3505% | 5.2824% / 3.4245% | positive exploratory candidate |
| Load3 B4/L32/G512 | FP32 fc_out split-K8 | 0.7361% | 0.8469% / 0.6253% | smaller positive signal; samples overlap |

The single pre-existing screen had one warmup and three measured generations per
load in each of A1/B1/B2/A2, with all raw samples retained. Load2 candidate
samples were below all control samples in this screen; Load3 samples overlapped.
No new ABBA or hardware run was performed when creating this branch. Neither
signal is a formal integration or official evaluation result. No claim is made
that all future inputs yield identical Tokens or that a positive load automatically
establishes performance for unchanged loads.

The tested full candidate uses split-K8 on both Load2 and Load3:
`positive_load_candidates/both.py` re-exports exactly the screened class from
`fc_out_splitk8_token/solution.py`. Its kernel and class are unchanged from the
executed commit. `positive_load_candidates/load2.py` and `load3.py` offer new
per-load-only entry points with the other load remaining on accepted split-K4.
These selective entry points have CPU route tests only; they were not the code
executed in the screen and have **not** passed DCU Token, lifecycle, Graph/KV or
performance verification. They do not replace `submission/solution.py`.

Switches at equal KV capacity and transitions to Load1/4 restore original
bindings and invalidate the single-step Graph when necessary. CPU fakes check
these routes; hardware behavior must be verified before integration. A future
user-authorized promotion must validate the selected actual entry, all four
complete public Tokens, mixed-route and same-capacity lifecycles, Graph/KV,
compile boundaries and per-load performance against the then-current
integration. Preserve the existing screen and do not infer approval to merge.

## Evidence

Executed `7a71ee7a9601921a9d69f67cfa081d086c6637d9`; evidence package
`20261104T083749Z-exp-fc-out-splitk8-token-n6inehna.tar`, SHA-256
`c3a81cd70678f73329eb872edcb21509a9cca933c5daaa2430406a64525b498a`.
Original server result directory:
`/public/home/xdzs2026_b0651/results/20261104T083749Z-exp-fc-out-splitk8-token-n6inehna`.
Local offline checker passed and recomputed the decision; all six stages
exited 0. Two full-token stages matched 9,216/9,216 tokens and 48 timed requests
matched 55,296/55,296 tokens. Recorded source/runtime identity, accepted B4/B8
split-K4 control binaries and candidate saved binaries were checked. The B8
candidate partial/finish HSACO SHA-256 values were:

- `cf0d1d96819affd68506c884218e989ef520e1366af6d440f77b8479854ffa88`
- `08c40e4d85ce7559953a515c7c94b8994628773e9012064f5eab55c61153cd50`

The B4 candidate partial/finish SHA-256 values were:

- `eb5f27eb6cdc92ed410419a47f0e9f3c23077ef00665cac786459ee06cc9c032`
- `58057731de999e098b415c53432779da23e8ad90358c517ef361383b7aed015e`

Candidate binaries in token, B1 and B2 stages matched their corresponding
recorded hashes. Binary hashes can change with compilation path or relinking;
changes require inspection and must not automatically be called algorithmic
changes. The source, binary and runtime identity are recorded outside timing.

Local checks: `python positive_load_candidates/check.py`,
`python fc_out_splitk8_token/check_routes.py` and
`python fc_out_splitk8_token/check_review.py`. These CPU fakes do not validate
DCU execution.
