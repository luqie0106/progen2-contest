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

## Joined F168 weight layout

`run.py --mode joined-layout --accepted-cache-archive PATH` compares the
current F168 with a copy of each FP32 weight in `[168, 24, 64, 64]` order.
Each K64 iteration reads one contiguous 16 KiB block. Both arms use 168
workgroups, the same dot shape, K accumulation order, bias, and output layout.
Packing happens before timing and its additional storage is recorded.

Each load runs in a fresh process. The warmed integration supplies the
identity and split-K4 artifacts. A full public eager request with exact
outputs supplies activations from all 27 layers at positions 32/159/286
for Load2 and 32/287/542 for Load3. Each arm captures a 27-layer projection
sweep per position. The probe checks finite FP32 QKV and fc_in outputs bit
for bit and checks both Graphs before and after their measured stages.
The A1/B1/B2/A2 order has three warm replays per stage, then all 20 measured
event samples. The local gate requires at least 2% pooled median reduction
and both mirrored median comparisons positive at each of the six positions.

The archive contains original activations, eager output pairs, compiled
artifacts, and all event samples. Run `review.py` on the exact run directory
to recompute the decision. A passing result is a local operator result.
A full candidate requires separate Token, lifecycle, Graph/KV and four-load
unprofiled Benchmark validation.

## Split-K4 fc_out N32 partial

`run.py --mode fcout-n32 --accepted-cache-archive PATH` captures real post-GELU
fc_out inputs from the current integration. It compares the accepted N64
split-K4 with one N32 partial, increasing the first kernel from 96 to 192
workgroups. Both arms use the same weights, four K partitions, 24 K64
iterations per partition and the same accepted finish HSACO. The runner checks
those identities and retains the actual N32 code object.

Use the same three positions per load and 27-layer Graph sweeps as the layout
probe. Check finite FP32 fc_out outputs bit for bit and check each Graph before
and after timing. Keep all 20 events in each A1/B1/B2/A2 stage. All six positions
must have at least 2% pooled median reduction and both mirrored medians positive.
The offline review reads the raw activations, outputs and event samples and
recomputes the local decision.
