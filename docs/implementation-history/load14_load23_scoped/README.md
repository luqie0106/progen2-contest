# Load1/4 multi-token plus scoped Load2/3 projection

Status **INCONCLUSIVE**, awaiting real four-load combination validation.
See `REVIEW.md` for the source/evidence review and original failed verdicts.

Branch `exp/load14-multi-token-load23-scoped` starts at the existing combination
and genuinely merges `origin/exp/load23-scoped-premerge@bb6274b`.
Public strategy dispatch remains Load1/4 fixed K16 and Load2/3 single-step Graph.
Only Load2/3 receive ordinary F168 Joined. Load3 uses long-KV Tile128. The donor
config's Load4 joined shape is excluded in this branch.

Run `python -u load14_load23_scoped/run.py` on an exclusive gfx936. The prior
combination is the matched control. Complete four-load Tokens and five mixed
requests precede timing. Capture records show actual function identities and call
counts for both entries. The original Benchmark and measured compile/Graph/KV
checks are reused. Positive fast screen results enter small alternating
confirmation under the frozen criteria in REVIEW.md.

Every success or failure writes identities, raw samples, compiler artifacts,
logs and exit code under `/public/home/xdzs2026_b0651/results/`, applies 777 modes
and prints RESULT_DIRECTORY/EVIDENCE_TAR. A failed child prints its log tail.
Check that exact result directory using
`python load14_load23_scoped/check.py <RESULT_DIRECTORY>`.

Standalone donor tools continue describing their original candidate and rules.
The new combination has its own policy and execution entry. This implementation
awaits DCU numerical, capture and end-to-end performance results. The original
integration and default submission entry retain their existing source.
