# Updated engineering conclusion (2026-11-03)

This section supersedes earlier interim statements below. Main family attribution is now supported; graph-node-handle identity and helper ownership remain open. No extra DCU collection is recommended for the present engineering shortlist.

|node|B1 / B4 main kernel ms per step|confidence and evidence|
|--|--|--|
|joined [B,1536]×[1536,10752]|2.122709 /2.134780|high: direct pre-capture shape/launch/kernel links, exact full-name replay match, all-layer semantic anchors; GSU1 MT64x16x16 (B4 WGM8)|
|fc_out [B,6144]×[6144,1536]|1.202529 /1.293219|high inference: native source + rocBLAS shape/solution logs + exhaustive remaining-family check + all-layer anchors; B1 MT32x32x16 GSU8, B4 MT64x16x16 GSU8 WGM1|
|out_proj [B,1536]×[1536,1536]|0.515430 /0.487860|high: direct links plus replay anchors; MT32x16x16 GSU4|
|QK head-batched [1,96]×[96,C]|0.151100 /0.631040|high: direct links plus replay anchors|
|PV head-batched [1,C]×[C,96]|0.251580 /0.605830|high: direct links plus replay anchors|

Times are original frozen trace family aggregates, excluding helpers, not new instrumented-run timings and not complete node latency. Each family has 432 original-window calls =27/step. Reused kernel names may identify implementation families rather than individual graph nodes. fc_out remains inferential, not direct call-to-node proof.

Optimize investigation priority: (1) joined, (2) fc_out, (3) out_proj. First two dominate main-kernel time and weight traffic; all are GEMV-like B1 / small-M B4 with low ideal AI, so B (bandwidth/reuse limitation plausible), not A (proven compute inefficiency). B4 Attention main kernels together exceed out_proj time; investigate its measured bandwidth/cache behavior before prioritizing a new batched GEMM. lm_head is low priority. C remains appropriate for actual instruction-path efficiency and helper/node utilization; no verified BW peak or traffic counters support those percentages.

fc_out check: `python tools/check_fc_out_attribution.py`. Logs contain 189 fc_out gemm_ex calls per B (7 host-executed steps including initial precompile, three profiled warmups and capture; replay adds no host BLAS call). Every call has transpose/none, rocBLAS m/n/k=1536/B/6144, FP32, beta=1; solutions B1=10354 and B4=8891. Within the directly observed pre-capture device window, after excluding the five other shape-linked matrix operations including lm_head, exactly one main Cijk family remains (81 calls). Its FULL name equals the frozen fc_out-anchor family. This closes the operation-set attribution with high confidence without pretending capture and replay share matrix correlation IDs. See fc-out-crosscheck.json.

Remaining limitations: no explicit graph node handles/dependencies; Cijk_S helper sharing/ownership unresolved; arithmetic path and physical HBM traffic unverified. Therefore no fabricated node utilization. The historical sections below preserve the evidence progression and ideal shape tables; native fc_out traffic correction near the end applies.

---

# Graph GEMM attribution — frozen ceef0bc3

## Decision
Prioritize joined projection, fc_out, then out_proj for **bandwidth/reuse investigation (B)**, ordered by weight traffic, not proven kernel time. No matrix qualifies for A (proven compute-efficiency opportunity). QK/PV are B by shape but C for measured attribution; do not prioritize a new Attention GEMM without its time. lm_head is small (32 vocabulary) and presently low priority. This is a theoretical shortlist, not authorization to implement candidates.

## Provenance and attribution
Base aa391b6; execution ceef0bc3da79cf440129612a297a276400dd06f9. Remote integration now 3321e466a48562fc950f95c0ad7b91ebb06f97cc; graph-dataflow-premerge aa391b66ee79db241e5aca3e4d20dd5df660fed0. Existing checkout and other worktrees were untouched. Actual entry metadata: graph_dataflow_fusion/solution.py. Environment evidence: Torch 2.4.1, HIP 6.1.25065, BW gfx936, 80 CUs, FP32 highest, TF32 false.

Archive: Desktop/运行结果/decode-profile-20261102T135822Z-3C0Xng(1).tar; extracted locally under run/, not committed. Script consumes both decode.trace.json files. Audit JSON records actual categories, correlation join results and top kernel names/times. CSV in this archive is decode.trace.kernels.csv, not graph-kernels.csv.

|B|family|calls in 16 steps|ms/step verified from Trace|matrix mapping|confidence|
|--|--|--:|--:|--|--|
|1|MT64x16x16 GSU1|432|2.123|unresolved candidate set below|no unique attribution|
|1|MT32x32x16 GSU8|432|1.203|unresolved candidate set below|no unique attribution|
|4|MT64x16x16 GSU1 WGM8|432|2.135|unresolved candidate set below|no unique attribution|
|4|MT64x16x16 GSU8 WGM1|432|1.293|unresolved candidate set below|no unique attribution|

Candidate set: joined, fc_out, out_proj, QK/PV; auxiliary split-reduction kernels must remain separate. 432=27 layers ×16 replays is compatible with one per-layer operation, but cannot select its identity. lm_head is once per step, so a sole lm_head interpretation is incompatible with 432 calls under this window. Matrix bucket totals 4.519/5.460 ms include helpers and Attention.

Actual verification: B1 8816 and B4 9264 kernels join by correlation to hipGraphLaunch; 32 kernels each join hipLaunchKernel. Host APIs contain no BLAS calls or capture begin/end (hipStreamIsCapturing is merely a query). Kernel args expose only External id, correlation, device, kind, stream. No launch dimensions or graph-node handles. ac2g flow events cannot recover absent matrix parameters: their links ultimately identify graph submission. Capture host operations are outside this replay profile. Thus no trustworthy family→shape mapping or node utilization is available.

Frozen source: cross_module_gemm/solution.py concatenates qkv weight (3W,W) and fc_in (4W,W); _joined_tail calls original activation and fc_out. graph_dataflow_fusion/solution.py calls out_proj, SDPA and lm_head. Config W=1536, heads=16, head width=96, layers=27, vocab=32. Request diagnostics confirm capacities 288/544. Full capacity math SDPA is distinct from current visible prefix.

## Shape Roofline
shapes.csv is authoritative numeric table: per layer, per step except lm_head (once). FLOPs=2MNK; bytes=4(MK+KN+MN)×head batch. Linear weights=4KN once shared across batch. QK/PV have no persistent weights; their K/V operands are activation traffic, not zero traffic. B1 is GEMV-like, B4 small-M GEMM; QK/PV are strided/head batched GEMMs with M=1.

|node|B1 FLOPs|B4 FLOPs|weight bytes|B1 total bytes|B4 total bytes|AI B1 / B4|
|--|--:|--:|--:|--:|--:|--|
|joined B×10752×1536|33030144|132120576|66060288|66109440|66256896|0.4996 /1.9941|
|fc_out B×1536×6144|18874368|75497472|37748736|37779456|37871616|0.4996 /1.9935|
|out_proj B×1536×1536|4718592|18874368|9437184|9449472|9486336|0.4993 /1.9896|
|QK head batch 16B, 1×C×96|884736|6684672|0|1794048|13533184|0.4932 /0.4939|
|PV head batch 16B, 1×96×C|884736|6684672|0|1794048|13533184|0.4932 /0.4939|
|lm_head B×32×1536|98304|393216|196608|202880|221696|0.4845 /1.7737|

These are compulsory logical operand bytes, NOT demonstrated HBM reads. Cache residency, repeated reads, GSU workspace and copies can alter actual traffic. Biases, GELU, normalization, residuals, softmax, masking and RoPE are outside individual GEMM bounds. Joined writes its packed output; fc_out reads the activated 6144-wide intermediate. Unfused activation adds at least one read+write (8B×6144 bytes). Materialized QK score/probability tensors require at least a score write, softmax read/write and PV read: the pair's table already includes score write and probability read; softmax alone adds at least 8×16B×C bytes, excluding masking/scaling passes. Do not sum per-node bytes as compulsory HBM bandwidth.

Let P_SIMD be verified standard FP32 SIMD FLOP/s, P_matrix(mode) the verified matrix mode peak, and W the verified sustained bandwidth at the modeled memory level. Per row: compute bound time F/P_path; bandwidth bound time bytes/W; throughput ceiling min(P_path,AI×W). With W in TB/s, bandwidth ceilings in TFLOP/s are approximately 0.5W (B1 Linear), 2W (B4 Linear), 0.494W (Attention). Ridge point P_path/W decides classification. No verified BW board clocks/bandwidth specification or instruction disassembly is present; do not substitute another gfx9 board's peaks. Kernel names alone do not prove SIMD vs matrix instructions. FP32 highest/TF32 false does not identify every vendor implementation path. Accordingly numeric compute peaks and numeric utilization are intentionally unavailable.

No reliable node time means measured node TFLOP/s has no finite useful upper bound from these aggregates; only formal lower bounds F/T_bucket when assuming inclusion, which are not performance estimates. Neither 4.519 nor 5.460 ms may be assigned to an individual Linear. B1/B4 profiler device timings are instrumented, not ordinary benchmark latency.

## Remaining evidence / minimal optional collection
The inspected out-proj rocBLAS archive contains API headers, not shape-call logs; it cannot establish this graph mapping. No same-run rocBLAS shape log is in the decoded archive. A minimal next collection should use the exact frozen entry/settings, B1 and B4, one capture and one replay after normal initialization, enabling ROCBLAS_LAYER=1 with a per-process ROCBLAS_LOG_TRACE_PATH. Capture logs can establish API shapes/transposes/strides but alone do NOT map replay families. Require either graph node→captured launch metadata (shape-call ordinal, kernel identity, node handle), or a bounded eager execution of the same captured step with explicit BLAS-call/kernel correlation; check identical selected kernel names before extrapolation. Stop if capture logging is suppressed. This needs model loading plus two captures and a few steps; startup dominates, wall cost is unknown until environment access. No full profiler rerun, no automatic DCU execution. Missing capture parameters and node identity cannot be reconstructed from replay graph correlation.

## Reproduce
From worktree root: `python tools/analyze_graph_gemm.py` (Python standard library only). Place the original archive contents under run/ first. Outputs: shapes.csv and trace-audit.json. No model, benchmark or precision code changes.

Audit supplement: Trace SHA256, flow phases and CPU operator names are in trace-audit.json. CPU operators are replay-side fills, not matrix calls. Frozen graph/joined source files have no diff from aa391b6 to ceef0bc3. Raw evidence remains untracked.

## Semantic-anchor candidate attribution (follow-up)
Run `python tools/graph_gemm_anchor_candidates.py`. All 16 replays ×27 layers in both traces pass the same structural check. See anchor-candidates.json for full family names, counts, durations and first-replay kernel ordinals. This narrows the former unrestricted candidate set; it does not establish node handles or matrix arguments.

|candidate node|B1 family / ms per step|B4 family / ms per step|evidence and confidence|
|--|--|--|--|
|joined|MT64x16x16 GSU1 /2.122709|MT64x16x16 GSU1 WGM8 /2.134780|last matrix before each unique RoPE anchor; consistent with joined→bias→RoPE; strong sequence hypothesis|
|fc_out|MT32x32x16 GSU8 /1.202529|MT64x16x16 GSU8 WGM1 /1.293219|first matrix after each unique GELU anchor; matches frozen tail; strong sequence hypothesis|
|out_proj|MT32x16x16 GSU4 /0.515430|see full family JSON /0.487860|second matrix after Softmax and before GELU; strong sequence hypothesis|
|QK|MT16x16x16 GSU1 /0.151100|see full family JSON /0.631040|single matrix between RoPE and Softmax; strong sequence hypothesis|
|PV|MT16x16x32 GSU1 /0.251580|see full family JSON /0.605830|first matrix after Softmax; strong sequence hypothesis|

Each candidate has 432 calls/window, 27/step. Unlike the previous unrestricted table, this hypothesis uses independent semantic anchors from frozen source and verifies every replay; nevertheless same-stream temporal ordering is not a captured dependency graph. Therefore these times remain conditional, auxiliary Cijk_S time is excluded, and no actual node utilization is asserted. The two dominant families are now strongly associated with joined and fc_out respectively, pending direct shape/node proof. Bandwidth/reuse triage remains joined then fc_out; B4 Attention warrants attribution confirmation given its larger candidate time. Final completion of unique attribution still requires the minimal capture/BLAS-to-launch evidence described above.

## Independent direct shape evidence
`python tools/check_isolated_out_proj_evidence.py` inspects the existing capture.IUOXOjWi.tar.gz without extracting tensors. Nine isolated traces (isolated_03/04/05: M1; isolated_15/16/17/21/22/23: M4) contain aten::mm inputs [M,1536] and [1536,1536]. Both Cijk_S and the MT32x16x16 GSU4 kernel correlate to host launches whose External id equals the aten::mm External id (18 direct links). Full host records, names and member hashes are in isolated-out-proj-evidence.json. This is a direct shape→kernel mapping in a separate existing run, not a guessed temporal join. It independently corroborates out_proj and identifies Cijk_S as a GEMM helper in those isolated operations. Do not transfer its duration or helper placement to the frozen Graph; a family may serve more than one shape.

The frozen Graph out_proj candidate is therefore supported by both repeated semantic anchors and a separate same-shape direct linkage. Joined/fc_out remain sequence hypotheses. Their full unique attribution is still open; none of these findings proves the vendor arithmetic instruction path or numeric hardware peak.

## Further existing-evidence search
Inspected fixed-mlp-results, mlp-fp32-comparison, shape-inventory and old mlp-paired-profile archives. The old paired MLP B1 traces contain 872 aten::mm/addmm events each, with host-launch correlation but no Input Dims (record_shapes absent for these events). They cannot directly establish the joined/fc_out shapes. Their matching shortened MT/GSU labels are not sufficient to transfer identities across runs. The out_proj isolated archive remains the only inspected direct same-shape supplemental linkage. See MINIMAL_COLLECTION.md for the exact remaining proof obligation and bounded collection plan. No DCU session has been launched; full unique attribution is explicitly still incomplete.

## New bounded collection: 20261103T005052Z (supersedes earlier evidence status)
Input ZIP is stored in Desktop/运行结果. Execution 17533f4; both collection processes succeeded. `python tools/analyze_new_gemm_capture.py` writes new-capture-audit.json, with trace hashes and shape/direct-link counts. Before hipStreamBeginCapture, join aten matrix External id to host launch External id, then host correlation to device activity, requiring host containment in the CPU matrix interval. Each B has 81 direct links (3 warm steps ×27 layers) for joined, QK, PV and out_proj. Every FULL kernel name matches that role's frozen replay family exactly, not merely its MT/GSU substring. This independently confirms the four shape→family associations in the same unchanged computation entry. Their individual frozen Graph node IDs are still unavailable; replay assignment additionally relies on the previously audited repeated semantic anchors.

fc_out still has no aten matrix shape event: native.cpp calls rocblas directly. Its source sets rocBLAS m=1536,n=B,k=6144, transpose/none, beta=1 and explicitly initializes output from bias. The rocBLAS logs now permit checking these calls, but lack launch IDs tying an individual API record to a graph node. Therefore fc_out remains a strong source/anchor attribution rather than direct node proof; do not silently promote it because other roles are resolved.

Data-model correction: native fc_out bias initialization and beta=1 require an additional output-sized write plus read beyond the beta=0 ideal table: +8×B×1536 bytes (12288 B1;49152 B4), plus reading the 1536-element bias at least once (6144 bytes). Thus the table remains an ideal GEMM bound; actual native-path compulsory logical bytes are at least 37797888 (B1) and 37926912 (B4), before workspace/cache effects. No numeric utilization is computed from the new instrumented run.

Important rejected evidence: if capture/replay correlation fields are combined indiscriminately, spurious mappings such as _gelu→joined appear. The new script deliberately uses only pre-capture direct links. No capture-to-replay shared correlation assumption is made. No further collection is needed for the four corroborated shape-family identities; fc_out direct node proof remains the outstanding issue.
