# Full-step Graph integration decision

- Decision date: 2026-11-02.
- User decision: **MERGE_ACCEPT**.
- Target: `integration/fp32-optimized`.
- Frozen source: `exp/full-step-graph-premerge@8eeab99b9ab9ba919e8bb9ece155f9de9e4dc266`.
- Previous target: `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`.
- True two-parent merge: `2c8355a63355c01a9c52b97b37728ac75c0b5cea`.
- Current entry: `full_step_graph/solution.py`.

The user accepted the real combination, frozen controls, two independent
sessions, public Token/lifecycle and repeated per-load performance evidence.
The measured source is 8eeab99. Extracted raw evidence and review are preserved
on the source branch at d2d7748, without importing that later evidence commit
into this frozen merge.

The initial approval requested a post-merge entry/public-Token regression.
The user then explicitly superseded that request: “不跑回归了，merge进去就行”.
Post-merge regression is **WAIVED_BY_USER / NOT_RUN**, not PASS. No third
performance round or new hardware inference was executed for this promotion.

Inference sources and the original tester/benchmark remain identical to the
approved frozen source. This decision does not claim full-model floating-point
bitwise identity or official contest scores. No promotion into main is authorized
or performed. The existing integration worktree is preserved; the merge is
prepared in an isolated worktree and published by fast-forward remote update.

## MLP inclusion and reverse-ablation anchor

Both original branches are ancestors of this merge:
`feat/mlp-block-dispatch@b526f9b` and `feat/mlp-optimization@ce2e210`.
Their runtime directories match the merged tree byte-for-byte. Native decode
MLP and custom GELU are already included; no duplicate merge is necessary.
`full_step_graph._step` executes `block._mlp_decode(x)` in all 27 blocks, using
the frozen native LinearPlan bindings and installed custom GELU.

The pre-Graph native MLP experiment reported per-load time reductions of
1.764277%, 2.736610%, 2.332870% and 3.868021% vs qk_joint_rope, with full Token
agreement; see reports/mlp-block-dispatch/full-model01/. These gains are not
added to the Graph result and do not establish its isolated value under Graph.

Freeze this full integrated runtime as the reverse-ablation anchor. In a later
separate experiment, compare it against native-MLP-off with custom GELU retained,
then custom-GELU-off with the chosen Linear path retained; keep the same Graph,
KV, RoPE, inputs and per-load measurements. The existing full_step_eager entry
is available for Graph-off comparison. Disabling static KV changes the Graph's
shape/address premise and must be treated as a coupled change, not a falsely
independent switch. No ablation was run or runtime switch added in this merge.
