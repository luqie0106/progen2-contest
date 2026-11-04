# Load2/3 current-integration decode diagnostic

Base: `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`. This is a diagnostic,
not an optimization candidate or a Benchmark. It does not change inference.

The ordinary `--profile-tokens 8` changes the request shape and disables the
exact Load2/3 routing, so it is unsuitable for observing this integration.
Each load runs in a fresh process. After warmup, it runs the full public
request twice, once with device events and once with the profiler, over replay
indices 64–71 (zero based). Both passes reuse the warmed Graph and verify the
entire output and KV progress. The device event pass excludes profiler overhead.

Each process checks the active Attention, Joined and fc_out bindings and the
accepted fc_out HSACO hashes, saves the native extension and runtime identity,
and checks the complete generated outputs and Graph/KV progression. A changed
JIT artifact stops the run and preserves its actual binary and hashes; this is
an identity mismatch requiring inspection, not proof of a numerical change.
The native `.so` must be set by `PROGEN_MLP_NATIVE_SO` and match the accepted
hash. Newly generated Triton/Inductor caches live under the run directory.

The runner preserves failure logs and exit codes and packages the actual run
under `/public/home/xdzs2026_b0651/results/`. After extracting that exact
archive, `python load23_decode_diagnostic/review.py <extracted-run-directory>`
rechecks the saved public outputs, progress, identity and split-K4 artifacts
and rebuilds the profile summary. `paired-window.json` separates event timing
from cumulative device activity. Its kernel counts and durations distinguish
all observed activities from those with a unique correlation to a Graph launch.
The exact-symbol observations are kept separate from operator attribution.
Graph launch correlation cannot identify individual operators within a replay.
The archive includes the raw trace, device activity CSV and full outputs.

Local syntax and observer tests do not validate HIP, profiler graph visibility,
or full Token outputs. Real-device execution and review remain pending.

`run.py --mode overlap` runs the separate one-layer feasibility probe described
in `OVERLAP_DESIGN.md`. It samples three positions per load during a complete
eager request, saves sampled tensors and layout metadata, then compares the
sequential and two-stream Graph outputs bit for bit against that same actual
trajectory before recording five A/B/B/A cycles. It preserves every event
sample. Offline review checks the sample order and repeated branch, residual,
and KV comparisons, then reports paired timing by position. This tests a hot
layer, not 27-layer rotation or complete generation
speed. Eager and Graph mode may differ numerically; a mismatch stops the run and
is evidence to investigate, not a performance result. Graph capture, stream
safety, and execution have not yet been validated on the DCU.

The acceptance archive `20261103T235507Z-detached-2_6e3lnl.tar` contains the
four accepted split-K4 cache entries. Profile mode requires its path via
`--accepted-cache-archive`. The runner checks the archive and HSACO hashes,
copies only those entries into the new run's Triton cache, and rewrites the
cache manifests to point to the copies. `accepted-cache.json` records the
source and copied paths. Each worker still checks the actual compiled HSACO
against the original accepted hash before probe timing.
