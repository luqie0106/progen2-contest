# Minimal attribution collection — prepared, NOT executed

Purpose: resolve joined and fc_out shape→captured kernel identity for frozen ceef0bc3, and validate that replay executes those captured nodes. Existing replay correlation identifies hipGraphLaunch only. Existing old MLP profiles have aten::mm/addmm launch correlations but no input shapes. Isolated out_proj evidence does not cover joined/fc_out. No additional full generation benchmark or full profiler suite is needed.

Use a separate process per B1/C288 and B4/C544, same frozen model entry and environment, highest FP32 and TF32 disabled. Avoid performance timing claims from an instrumented capture. Reuse existing weights and compiled caches. Cost: two model initializations, two captures and a few warm/replay steps; model startup dominates; no defensible wall-time estimate exists from current evidence. Do not run a 256/512-token request merely to collect shapes.

Required artifacts, in priority order:
1. Exact source SHA and hashes of entry, environment, request capacity, loaded rocBLAS library, FP32 settings.
2. ROCBLAS_LAYER=1 and process-specific ROCBLAS_LOG_TRACE_PATH set before process start. Keep capture API entries including transpose, m/n/k, lda/ldb/ldc, batch/strides, alpha/beta and pointer fields. Trace logs alone are not replay attribution.
3. Record capture itself (not only replay) with shape recording enabled. Preserve aten::mm/addmm/bmm External id → host launch correlation → full kernel name. Explicit annotations around joined projection, out_proj and fc_out may aid readability but are not substitutes for API shape records. Do not change calculation, tensor layout or dispatch. Capture profiling may be unsupported; stop rather than silently fall back to a different path.
4. For genuine replay proof, obtain captured graph node handles and kernel names/parameters plus dependency edges via the installed HIP graph introspection interfaces. Check available exported APIs and header signatures first. Relate captured launch records to nodes using actual identifiers/arguments, not wall-clock adjacency. Replay once and compare full kernel multiset with original frozen replay, retaining helpers separately. If APIs cannot expose identity, report capture/eager shape evidence as corroboration only.

Acceptance:
- joined logical [B,1536]×[1536,10752]; fc_out [B,6144]×[6144,1536]. rocBLAS column-major m/n can be swapped; normalize using transposes, leading dimensions and pointers, not bare m/n.
- shape call links to captured full kernel name, and node identity/dependency links it into the replay graph.
- split-K helper and GEMM are grouped only by proven graph dependencies or same BLAS launch record.
- all 27 layers agree, or report actual per-layer differences.
- if capture yields no shape/launch association, do not claim success from a separate microbenchmark.

No executable DCU runner is supplied because the necessary graph-inspection API availability and capture-profiler support have not been established. The next authorized lightweight collection should first verify those capabilities; avoid building an interception framework speculatively.
