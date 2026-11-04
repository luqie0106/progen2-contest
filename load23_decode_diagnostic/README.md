# Load2/3 current-integration decode diagnostic

Base: `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`. This is a diagnostic,
not an optimization candidate or a Benchmark. It does not change inference.

The ordinary `--profile-tokens 8` changes the request shape and disables the
exact Load2/3 routing, so it is unsuitable for observing this integration.
Instead, each fresh process performs a full public request and records eight
actual graph replays, starting at replay index 64 (zero based). This is an
early/middle window, not the complete generation or a stand-alone benchmark.
The profiler is explicitly stopped and a trace exported at that boundary.
It may not expose every internal graph kernel; no attribution or coverage is
inferred from kernel names alone. Profiling and synchronization add overhead.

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
checks the saved public outputs. In profile mode it creates an activity-name
CSV for each load. Device activity durations are
cumulative; they are not wall time, and names do not establish module ownership.
The raw trace and full outputs remain in the original archive.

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
four accepted split-K4 cache entries. Pass its path using
`--accepted-cache-archive`. The runner checks the archive and HSACO hashes,
copies only those entries into the new run's Triton cache, and rewrites the
cache manifests to point to the copies. `accepted-cache.json` records the
source and copied paths. Each worker still checks the actual compiled HSACO
against the original accepted hash before probe timing.
