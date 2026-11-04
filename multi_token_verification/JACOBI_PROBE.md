# Previous-prediction Draft: bounded probe

This is a small Jacobi-style experiment, not the full Lookahead Decoding
algorithm. Each row proposes up to four tokens from its previous target-model
verification outputs; the most recently confirmed token fills any remaining
positions. No reference, future target token, trained Draft, extra model weights
or other request is used as a candidate source. Each target prediction is
verified again before it can be committed. Guesses and row state are local to
one generate call.

`--stage jacobi-probe` runs at most 16 verification rounds per Load2/3.
Graph preparation and warmup are outside the timer. The timed region includes
target prefill, proposal construction, complete FP32 verification, transfers,
row compaction, and state management. It saves every iteration and the generated
prefix and checks the prefix against the reference only after generation.
The separately recorded single-Graph control generates the full workload;
its time is **not** directly comparable to the candidate's partial time.
This probe is neither complete-generation performance nor a Benchmark or ABBA.
No automatic promotion or retry is performed.

`python tools/check_jacobi_draft.py` checks the causal update and exact greedy
outputs with independent fake rows. This CPU simulation does not establish
DCU correctness or performance. Real hardware and offline checking remain needed.
The reference Lookahead Decoding work motivates the trajectory idea, but uses
additional branches and a candidate pool absent from this probe:
https://arxiv.org/abs/2402.02057

## Saved 2026-11-04 probe: offline same-position comparison

Evidence `20261104T022023Z-exp-jacobi-draft-ndpc9ja0.tar`, SHA-256
`1206d31514e9fa770e600599fd2a00fa2e42c1f5e61f00fc5dba6719321afba9`,
executed `eee0b4f853020f7e966fc3184491871f9a0aeb15`. Run
`python tools/analyze_jacobi_probe.py <explicit-evidence-tar>` to reproduce.

For each saved row and round, the offline comparison keeps the Jacobi run's
confirmed starting position and candidate count. It compares the saved accepted
prefix with a counterfactual that repeats the last confirmed token, evaluated
against the reference only after the probe. The comparator does not change
future starting positions and has no measured runtime; it is not a full run.

| Load | row-rounds | Jacobi accepted | repeat accepted | Jacobi first hits | repeat first hits |
|---|---:|---:|---:|---:|---:|
| Load2 | 128 | 273 | 196 | 96 | 58 |
| Load3 | 64 | 163 | 123 | 51 | 33 |

On Load2 row 3, the counts are 13 vs 2 accepted; on row 5, 11 vs 3.
These observations show previous target predictions supplied additional useful
information at these positions; they do not prove end-to-end speedup. Load3's
four inputs are the same as Load2's first four, so the two sets are not
independent samples. The original bounded probe and original stop decision stay
unchanged; no extrapolation or additional DCU run is implied.

## Separate matched-progress control diagnostic

`--stage jacobi-control --prior-jacobi-run <explicit-run-directory>` reads the
saved result, checks its original offline gates, validates recorded source
hashes and current device/software identity, and leaves the prior files intact.
It warms each actual full-load control, preserves the full request shape and
fc_out dispatch, then records a synchronized boundary when all control rows
reach the slowest candidate row's saved progress. It continues to the full
output and checks that output and each saved candidate prefix. The prior result
hash, both loaded-library identities and current execution identity are saved.

The control boundary excludes the final output conversion and requires a
timing synchronization; the saved candidate timing includes partial output
conversion. Candidate rows other than the slowest may have advanced farther.
Prior public input hashes were not recorded. These are different runs with
different instrumentation, so the result is a diagnostic comparison, not
same-work ABBA, a Benchmark score or a complete candidate result. Native JIT
hash differences require inspection and must not automatically be called a
numerical algorithm change. No candidate rerun or automatic promotion occurs.

### 2026-11-04 diagnostic result

Evidence `20261104T023933Z-exp-jacobi-draft-giveh901.tar`, SHA-256
`2e39ff4352385f1649efcfc8083fd95128a4dc676065b5408d06edde2b74f1b1`,
executed `49c4c272fa999c99b40258f266426fea16ac1649`; exit 0 and offline PASS.
It consumed prior result SHA-256
`dd07883312809d71f96559d0bb7105335b2cbbdf040a2db519c44721f8cca407`.

| Load | min prior candidate tokens | prior candidate wall s | control boundary wall s |
|---|---:|---:|---:|
| Load2 | 28 | 0.324655 | 0.144667 |
| Load3 | 30 | 0.297382 | 0.149835 |

This is an unfavorable diagnostic, not a same-work full-generation comparison:
the limitations above still apply and prior candidate rows advanced different
amounts. Full control output and saved candidate prefixes matched; FP32,
no-timer-capture, single Graph and fc_out binding gates passed. Relevant source
hashes and recorded HIP/rocBLAS libraries match the prior record. Native JIT
hashes differ: prior `a8af1297644db0afe620b6740f46779ab84647aecf62ae8234ff7b8d95676c0f`,
control `09c98e76c20578d787b21cabb463c3a39ba1d6595e725325c39887e97f952b6f`.
Compile/link commands match after removing the run-directory component, but the
archives omit the binaries, preventing a binary diff. Some autotune winners
also differ. No claim is made that the numerical algorithm changed or that the
two runs have identical compiled artifacts. The raw decision remains
`INCONCLUSIVE`; do not promote this candidate from these observations.
