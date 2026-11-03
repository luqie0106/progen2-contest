# Long-KV + compiled prefill: DCU four-load screen

**Result: NO_GAIN under the original four-load gate; not recommended for integration based on this single screen.** The combined run improved Load 4 and the sum of four means, but Load 1 regressed more than 1%. The user's later instruction to consider small gains motivated this additional screen; it did not erase the original per-load regression limit. One ABBA screen alone is insufficient to claim the small aggregate gain is stable.

- Integration parent: `73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`; actual tested combination commit: `2018072a9d71dbeb324fee10afc725d93797b61d`. The combination merge preserves the prefill feature and latest long-KV integration histories. The default integration entry remains unchanged; candidate subclasses it and enables B4/L512 prefill compilation.
- Evidence: `20261103T062403Z-detached-39hpy6fd.tar`, SHA-256 `e764538c0f5bce53d4408ef1e8760abb8e771c022875948684f096c5a156933c`; server result directory `/public/home/xdzs2026_b0651/results/20261103T062403Z-detached-39hpy6fd`. All four worker exit codes and overall exit code are zero.
- One independent-process A1/C1/C2/A2 screen, two warmups and three measured samples per process per load. The existing diagnostic Benchmark's unmodified full-generation timer was used, no profiler. Means below pool six samples per arm; positive reduction means faster.

| Load | Integration mean s | Combined mean s | Reduction | Mirrored A1/C1, A2/C2 |
|---|---:|---:|---:|---|
| 1 | 1.224350 | 1.237636 | -1.0851% | -0.1808%, -1.9856% |
| 2 | 1.609505 | 1.603548 | +0.3701% | +0.4921%, +0.2449% |
| 3 | 2.773317 | 2.763553 | +0.3521% | +0.8324%, -0.1308% |
| 4 | 0.481899 | 0.466514 | +3.1926% | +2.8873%, +3.4966% |
| Sum of four means | 6.089071 | 6.071252 | +0.2926% | — |

All six candidate Load 4 samples are faster than all six control Load 4 samples in this run. Other loads lack that separation; Load 3 mirrored signs differ and Load 1 shows substantial within-stage variation. The raw values are preserved in `summary.json`; no samples were removed. These are timing diagnostics, not official contest scores. The aggregate improvement is approximately 17.819 ms over the four workload means and is smaller than 1%; the Load 1 regression exceeds the original strict <1% limit.

Offline review checked every recorded measured output against the checked-in public reference: **48 requests, 55,296 / 55,296 generated tokens matched**. The archive contains exactly 24 observation records per process (reference, two warmups, three measured for each of four loads). Each measured request's device counters, positions, visibility, FP32 KV state, graph presence and replay progression match the expected request; KV pointers and capture count remain stable within each measured load. The recorded graph-capture route selections were cap288 for B1/B8 capacity 288 and long-tile128 for B4 capacities 544/576 in all four processes. These route-selection records do not independently count every kernel invocation.

Recorded runtime fields match in all four processes: BW/gfx936, Torch 2.4.1, HIP 6.1.25065, highest FP32, TF32 disabled, TunableOp disabled. The actual loaded native extension and rocBLAS path/hash match across the processes. All nine source SHA-256 values match the exact executed commit's Git blobs; local Windows working-tree bytes use different line endings, so raw working-tree SHA is not directly comparable. The 48 measured calls have zero observed compiled-tail backend invocations and graph breaks; the recorded Inductor/Triton entry counters and Dynamo stats are unchanged across each timed request. This observation does not cover every possible compiler entry point.

No four-load rerun, sample selection, Decode modification, automatic merge, or integration/main change was performed. Preserve the experiment branch and original evidence. The observed Load 3 long-KV improvement relative to an older integration is already present in both arms of this comparison and cannot be credited as an incremental prefill gain here.
