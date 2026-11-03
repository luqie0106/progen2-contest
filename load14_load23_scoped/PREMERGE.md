# Latest integration premerge

- Branch: `exp/load14-k16-load23-scoped-premerge`.
- A: `submission/solution.py` at integration
  `73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2` (long-KV Tile128 included).
- B: `load14_load23_scoped/solution.py`, preserved from
  `03e3735bc4cc3a57640e991f044fd26f8a26c0d6` via a real merge onto A.
- Load1/4: existing K16 multi-token verification; Load2/3: single-step Graph
  only, effective-length Attention / long-KV Tile128 respectively, scoped F168
  Joined for `(8,288)` and `(4,544)` only.
- Default submission remains A so the existing integration control is not
  overwritten. B is selected explicitly by the runner.

The original alternating-confirmation NO_GAIN is unchanged. Its Load1 second
mirror regression (1.184%) remains a failure of that experiment, not grounds
to discard the positively observed Load2/3 candidate. Those historical gains
are **not** the new integration-relative ABBA result.

Other remote candidates reviewed: Load2 batch-efficiency and Load3 attention
fusion are NO_GAIN; linear-budget is diagnostic only; fc_out split-K4 is an
operator probe without full-generation acceptance. None is enabled here.

## Frozen execution

`python load14_load23_scoped/premerge.py` reuses the existing worker, Token,
lifecycle, Graph/KV, capture-callable and unchanged Benchmark checks. Full
four-load Tokens must pass for both A and B before fresh-process A1/B1/B2/A2,
warmup=3, repeat=5. No preliminary screen, Profiler, retry or automatic merge.
Reuse existing FP32/numerical evidence because computation sources are unchanged;
the new combination's full Tokens and measured Tokens are still mandatory.

Retain the existing scoped policy: Load2/3 pooled mean reductions >1%, both
mirrors positive; Load1/4 pooled and both mirror regressions <1%; sum of four
load means decreases. All raw samples are retained. `MERGE_ACCEPT` is a
recommendation only. Failure retains the candidate and evidence.

The runner prints `RESULT_DIRECTORY` and `EVIDENCE_TAR` on success/failure;
storage is under `/public/home/xdzs2026_b0651/results/`, permissions777 before
archiving. Review only that printed directory:

```bash
python load14_load23_scoped/premerge.py --review /absolute/RESULT_DIRECTORY
```

`report.json` contains all per-stage samples, pooled means, mirror reductions,
four-load totals and decision. Incomplete execution is INCONCLUSIVE. Real DCU
Tokens/dispatch/ABBA are pending; local CPU checks are not hardware acceptance.
