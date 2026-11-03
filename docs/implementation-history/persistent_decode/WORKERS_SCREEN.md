# Fixed worker-count follow-up (UNTESTED)

Run `python -u persistent_decode/launch.py --workers-screen`. Same original
base, control entry, FP32 kernel arithmetic, tile dimensions, K reduction,
four warps, one stage and output layout. Only the grid and the existing WORKERS
stride parameter change. This is a follow-up diagnostic to the failed P80
prototype, not a replacement of its historical evidence or a broader megakernel.

| Arm | Workers | Tile tasks per worker | Question |
|---|---:|---|---|
| A | current | current compiled GEMM plus bias | Current integrated control |
| F | 168 | 1 each | Ordinary fusion control |
| P | 80 | 8 workers x3, 72 x2 | Original negative control |
| P84 | 84 | 2 each | Does removal of the third-task tail help? |
| P160 | 160 | 8 workers x2, 152 x1 | Does allowing more active blocks help? |

Tile IDs remain `pid + k*workers`. No tile reordering, register rewriting or
queue changes are combined into this test. Blocks are not pinned to CUs;
counts do not establish measured occupancy or a causal explanation by themselves.
P160 has little persistent work; its proximity to F is intentional and cannot
be advertised as broad persistent scheduling success.

Before measuring, all arms warm and capture. Ten fixed mirrored cycles use
A/F/P/P84/P160/P160/P84/P/F/A, giving 20 raw samples per arm per B1/B8. All
samples and all variants are retained. Each candidate independently needs
exact local tensors, graph-correlated trace evidence, and median device time
strictly below 0.99*min(A,F) on BOTH batches. Different winning worker counts
across batches cannot be combined into a pass. LOCAL_PASS still requires full
Token/Graph/lifecycle validation and complete generation before promotion.
The original `local_pass` row field describes P80; `candidate_decisions` is
the follow-up's per-candidate decision. No retries or automated best-arm rollout.

The raw whole-trace summary remains for backwards audit; `graph_trace` uses the
unique hipGraphLaunch correlation AND External id, excluding unrelated Fill
kernels. Missing/ambiguous launch is unavailable; no temporal/name inference.
`check.py <this-run>` recomputes both summaries and per-candidate decisions.

Why not run A/C/D/E at once: keeping native GEMM would leave only the independent
bias op in this boundary, which offers no meaningful chain of persistent tasks.
There is no queue/spin synchronization to remove. Register pressure is a valid
hypothesis even without spills, but measured F/P counts are equal, so separate
resource/lifetime changes are deferred until this single-factor diagnostic.
Larger fusion remains gated on local and full-generation gain.

Sources: [Triton persistence tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/persistence.html)
discusses imbalance and L2 effects on its tested NVIDIA kernels; it is not gfx936
evidence. [AMD register pressure analysis](https://rocm.blogs.amd.com/software-tools-optimization/register-pressure/README.html)
shows occupancy can be limited even without spills, on CDNA2/ROCm 5.4; its
device-specific numerical occupancy limits are not imported into this experiment.
