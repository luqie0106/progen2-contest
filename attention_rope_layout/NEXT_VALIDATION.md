# Next ABBA acceptance

Runtime remains identical to 4605031; only optional Benchmark boundary logging
and the repeat runner change. The runner checks tracked runtime sources and
fixed inputs against 4605031 before inference. The current commit hash records
the validation-tool revision as well; it is not the old report-only revision.

Before running, inspect `jobs -l`, `ps aux | grep -i '[p]ython'`, and
`ps -eo user,pid,ppid,stat,etime,args`. Include stopped (T) tasks, not just running
ones. Resolve related existing tasks explicitly; do not kill/resume automatically.
The repeat runner additionally refuses known related Python or stopped jobs.
It cannot determine whether arbitrary other processes use the DCU.

Run `bash tools/rerun_attention_rope_layout.sh` in the foreground and keep the
connection open. Do not use Ctrl+Z, bg, fg or switch jobs. Progress streams to
terminal and per-stage logs. Each invocation creates a fresh repeat.XXXXXX.
Do not reuse pair.XQhZXH or delete its anomalous sample.

A=rope_fp32_fused_mlp; B=attention_rope_layout; A1 B1 B2 A2; four workloads,
3 warmups and 5 measurements each; fixed FP32/Math/native/custom-gelu.
No Profiler, no new optimization, no repeat HIP compiler/precision capture:
all 80 full generation measurements still compare every Token with the fixed
FP32 public references. Previous HIP and full precision diagnostics are retained.

Each measurement records PID and UTC start/end in JSON; BEGIN/END also stream
to the log. Clock reads/log writes sit outside the original perf_counter interval;
generate and the following DCU synchronize are unchanged. UTC boundaries bracket
the measured interval but are not a replacement for time_s. Added logging may
influence between-measurement host state equally for A/B; no claim of zero overhead.
Stage names are recorded by the output directory and driver log. Process snapshots
before/after each stage include timestamps and stopped tasks. No periodic polling
or per-measurement ps is inserted. A task pause or external event remains a possible
confounder; no snapshot proves absence of contention throughout a measurement.

Acceptance: all 80 measurements completed with 100% Token agreement; retain all
raw times; total B time < total A time; positive mean decrease in both pairings
for every load; review A1/A2 and B1/B2 drift and unexplained slow samples before
claiming stability. No invented universal noise threshold. If stability is unclear,
keep the feature isolated rather than treating aggregate gain alone as acceptance.
Never use median substitution or post-hoc sample deletion to make it pass.
Only consider integration after offline review; no automatic merge.

Archive the exact printed result directory after Completed/Exit=0. Include all
JSON, logs, process snapshots and exit-code.txt. This remains a development
Benchmark, not an official contest record.
