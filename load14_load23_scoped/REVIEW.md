# Load2/3 source review and scoped combination

Reviewed source `origin/exp/load23-scoped-premerge` at
`bb6274bb5e5f4bb4d73affc6934e227a7f0e64fe`. Integration remains
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`.

## Source and evidence

The source branch composes existing ordinary F168 projection with device-length
Tile128 Attention. The actual projection uses IEEE FP32 dot accumulation and
FP32 bias, with four warps, one stage and FP fusion disabled. It uses the original
joined weights and preserves Q/V/K ordering. Scope selection happens in _allocate
before capture. Long KV remains the existing Tile128 route.

The source's `MERGE_SCOPE_DECISION.md` records user authorization limited to
Load2/3. It also explicitly records that config still includes B4/capacity576.
The new combination removes that shape from JOINED_SHAPES, leaving exactly
B8/capacity288 and B4/capacity544. The donor branch itself is preserved.

The donor records 12.6337% Load2 and 3.9224% Load3 reductions against integration,
and 2.9821%/3.7113% incremental reductions against its Attention-only arm. Its
original full-load verdict is NO_GO_SCOPED due to Load1 regressions. The original
record is retained. The referenced archive `20261103T114400Z-detached-jip14_7f.tar`
was unavailable in local Downloads/project results, so those session figures have
not been independently recomputed here. They are branch-reported evidence.

The ordinary projection kernel is also source-identical to this chat's previously
validated F experiment. Its unchanged operator evidence can be reused. The newly
scoped full combination requires fresh four-load Token and generation evidence.

## Actual strategy composition

| Load | New candidate route |
|---|---|
| Load1 B1/L32/G256 | Existing K16 multi-token, effective-length single-step fallback |
| Load2 B8/L32/G256 | Single-step Graph, effective-length Attention, F168 Joined |
| Load3 B4/L32/G512 | Single-step Graph, long-KV Tile128 Attention, F168 Joined |
| Load4 B4/L512/G64 | Existing K16 independent-row multi-token, existing verifier computation |

The candidate inherits the original Load1/4 router and reviewed scoped projection
class. Both original feature histories are genuinely merged. Original multi-token,
attention and projection kernels are preserved. The only donor configuration
change excludes Load4's joined shape. Same-shape allocation rebinds the existing
projection method without recapturing an already valid Graph.

Control is the prior Load1/4 multi-token plus effective-length-attention
combination. It already supplies effective-length Attention on Load2, so this
comparison measures the additional scoped projection in this combination.

Both entries require complete reference Tokens and mixed-route lifecycle checks.
During actual capture the worker records Projection/Attention function identities,
108 projection/attention/RoPE calls and 104 compiled-tail calls per capture.
Load3 must use long_kv_attention.solution.Solution._long_attention at B4/capacity544.
Both captures must use the fused full step. Initial metadata is explicitly labeled
as collected after input-independent preparation.

The unchanged Benchmark runs all four loads with 3 warmups and 5 measurements.
A0/B0 must improve Load2/3 by strictly more than 1%, limit Load1/4 regressions to
less than 1%, and reduce the sum of four load means. A positive screen enters
A1/B1/B2/A2. Target mirrors must both improve and unchanged-load mirrors must each
regress less than 1%. All raw samples are retained. No automatic retry or merge.
The previous combination's NO_GAIN remains recorded.

Local checks cover real class inheritance and shape allocation with GPU-call
stubs, exact scoped shapes, source preservation, capture observer restoration,
recorded callable validation, old-policy compatibility and new gate failure cases.
These checks do not execute HIP. Actual new-combination validation is pending.
