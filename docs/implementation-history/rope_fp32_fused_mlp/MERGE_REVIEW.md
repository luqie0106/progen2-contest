# 组合合并审查

## 来源与范围

- 第一父提交（RoPE）：`3c483f9df190e6f3caebd625ab87e85a9e2edc93`。
- 第二父提交（MLP）：`ce2e210d163de52e4c16d902d06cef0474ddf037`。
- 干净工作区从 `feat/rope-fp32-fused` 创建 `exp/rope-fp32-fused-mlp`。
- 正常执行 `git merge --no-ff origin/feat/mlp-optimization`，逐文件解决冲突。
- 不修改 main 或两个源分支引用，不使用 cherry-pick、全局 ours/theirs 或复制实现替代 merge。
- 将组合入口、检查和本记录纳入同一双父 merge commit。

## 五个冲突文件的决定

| 文件 | 决定与理由 |
|---|---|
| `docs/PRECISION_DIAGNOSTICS.md` | 保留 RoPE 的实验补充，继续描述 `--reference`、torch_equal、relative error。MLP 无额外独立内容被丢弃。 |
| `tools/diagnose_precision.py` | 逐处保留 RoPE 的 `--reference` 参数、指定参考路径、转换 double 前的 torch_equal 和 max_relative_error；其余兼容内容合并。 |
| `tools/check_precision_diagnostics.py` | 保留上述能力的原有测试，包括 Token 相同但 logits 不同的检查。 |
| `tools/benchmark_inference.py` | 保留 RoPE 的测量规则与原边界，接入 MLP CompileRecorder import 及自动合并的记录功能；begin 在原计时前，finish 在原计时后，不启用编译。 |
| `tools/profile_inference.py` | 接入 CompileRecorder import 及兼容记录，保留 RoPE launch API 白名单统计、模块报表、设备关联、partial 覆盖和事件采集流程。 |

自动合并项也已审查：`docs/PROFILING.md` 保留 RoPE 完整说明；
`tools/check_profile_inference.py` 同时保留 launch 统计和 compile 记录测试；
`tools/run_storage.py` 两边内容相同。
compile 记录只观察已存在的 session；组合无 session，不启动 torch.compile。
旧独立 compile 候选及其工具随真实 merge 保留，组合入口不调用它们。

## 组合新增变更

- `rope_fp32_fused_mlp/solution.py`：继承原 fused 入口，初始化后安装原 GELU 包装器，
  固定 Math/native/FP32，保留父类 metadata 并记录 MLP 安装状态。
- `rope_fp32_fused_mlp/__init__.py`：组合包。
- `rope_sdpa/solution.py`：将原 sdpa-auto 默认值提取为类属性，允许组合子类默认 Math；
  原入口默认及已有环境变量行为不变，无生成逻辑修改。
- `tools/check_rope_fp32_fused_mlp.py`：CPU 构造、真实安装器、参数身份、生成派发、
  Math 上下文、环境拒绝和异常传播检查。
- 本目录 README 与本合并审查。

## 两父差异核对原则

第一父的 baseline、public test、正式 runner、RoPE/Attention kernel、
cache 核心、module/hierarchy/device 归属文件与结果记录保持原样。
精度诊断和其原测试与第一父逐字相同。
第二父的 `mlp_fusion/`、`torch_compile/`、新增工具和证据档案保持原样。
Benchmark 与第二父相同；Profiler 相对第二父保留第一父的 launch 统计。
完整增删改清单按两个父提交分别列于下方。

本地验证结果另列于下方。没有运行服务器、完整模型推理、正式 Benchmark，
没有组合的 DCU Token/logits、目标编译产物或性能验收结果。

## 相对第一父（RoPE）的完整文件清单

```text
A	docs/analysis/gelu-gap-partition-5filqE/REPORT.md
A	docs/analysis/gelu-gap-partition-5filqE/analysis.json
A	docs/analysis/gelu-overhead-m7yCB2/REPORT.md
A	docs/analysis/gelu-overhead-m7yCB2/analysis.json
A	docs/analysis/gelu-overhead-m7yCB2/analyze.py
A	docs/analysis/gelu-overhead-m7yCB2/timing_comparison.csv
A	docs/analysis/gelu-profile-5filqE/REPORT.md
A	docs/analysis/gelu-profile-5filqE/analysis.json
A	docs/analysis/gelu-profile-5filqE/analyze.py
A	docs/analysis/mlp-evidence-archive/BENCHMARK_REVIEW.md
A	docs/analysis/mlp-evidence-archive/FORMAL_BENCHMARK.md
A	docs/analysis/mlp-evidence-archive/README.md
A	docs/analysis/mlp-evidence-archive/analysis.json
A	docs/analysis/mlp-evidence-archive/archive_manifest.json
A	docs/analysis/mlp-evidence-archive/process_statistics.csv
A	docs/analysis/mlp-formal-y2IZff/REPORT.md
A	docs/analysis/mlp-formal-y2IZff/analysis.json
A	docs/analysis/mlp-formal-y2IZff/analyze.py
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A1/driver.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A1/metadata.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A1/processes.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A1/result.json
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A1/run.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A1/source-run.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A2/driver.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A2/metadata.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A2/processes.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A2/result.json
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A2/run.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/A2/source-run.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B1/driver.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B1/metadata.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B1/processes.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B1/result.json
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B1/run.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B1/source-run.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B2/driver.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B2/metadata.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B2/processes.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B2/result.json
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B2/run.log
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/B2/source-run.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/commit.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/configuration.txt
A	docs/analysis/mlp-formal-y2IZff/original/mlp-formal-custom-gelu.y2IZff/git-status.txt
A	mlp_fusion/README.md
A	mlp_fusion/gelu.py
A	mlp_fusion/solution.py
A	mlp_fusion/triton_gelu.py
A	rope_fp32_fused_mlp/MERGE_REVIEW.md
A	rope_fp32_fused_mlp/README.md
A	rope_fp32_fused_mlp/__init__.py
A	rope_fp32_fused_mlp/solution.py
M	rope_sdpa/solution.py
A	tools/audit_compile_mlp_scaling.py
M	tools/benchmark_inference.py
A	tools/check_compile_benchmark.py
A	tools/check_compile_manifest.py
A	tools/check_compile_recording.py
A	tools/check_compile_stage.py
A	tools/check_compile_summary.py
A	tools/check_mlp_fp32_results.py
A	tools/check_mlp_fusion.py
M	tools/check_profile_inference.py
A	tools/check_rope_fp32_fused_mlp.py
A	tools/check_torch_compile.py
A	tools/compile_recording.py
A	tools/diagnose_torch_compile.py
A	tools/probe_torch_compile.py
M	tools/profile_inference.py
A	tools/run_compile_stage.py
A	tools/run_gelu_overhead_pair.sh
A	tools/run_mlp_fp32.sh
A	tools/run_torch_compile_server.sh
A	tools/summarize_mlp_fp32.py
A	tools/summarize_torch_compile.py
A	tools/write_compile_manifest.py
A	torch_compile/INVESTIGATION_MLP_SCALING.md
A	torch_compile/README.md
A	torch_compile/core.py
A	torch_compile/evidence/8900jE-audit.json
A	torch_compile/evidence/8900jE-timing-review.md
A	torch_compile/fixtures.py
A	torch_compile/solution.py
```

## 相对第二父（MLP）的完整文件清单

```text
A	attention_core/README.md
A	attention_core/ROADMAP.md
A	attention_core/core.py
A	attention_core/solution.py
A	docs/CPU_HCU_B1_FINDINGS.md
A	docs/CPU_HCU_SAMPLING.md
A	docs/FP32_COMBINED_BASELINE.json
A	docs/FP32_COMBINED_BASELINE.md
A	docs/KERNEL_LAUNCH_FINDINGS.md
M	docs/PRECISION_DIAGNOSTICS.md
M	docs/PROFILING.md
A	docs/ROPE_EXPANDED_CACHE.md
A	rope_cache/README.md
A	rope_cache/core.py
A	rope_cache/solution.py
A	rope_expanded/__init__.py
A	rope_expanded/core.py
A	rope_expanded/solution.py
A	rope_fp32_fused/README.md
A	rope_fp32_fused/RESULTS.md
A	rope_fp32_fused/SERVER_VALIDATION.md
A	rope_fp32_fused/__init__.py
A	rope_fp32_fused/core.py
A	rope_fp32_fused/environment-evidence.json
A	rope_fp32_fused/kernel.py
A	rope_fp32_fused/local-checks.json
A	rope_fp32_fused/results.json
A	rope_fp32_fused/solution.py
A	rope_fp32_fused_mlp/MERGE_REVIEW.md
A	rope_fp32_fused_mlp/README.md
A	rope_fp32_fused_mlp/__init__.py
A	rope_fp32_fused_mlp/solution.py
A	rope_sdpa/README.md
A	rope_sdpa/solution.py
A	tools/analyze_launch_overhead.py
A	tools/check_attention_core.py
A	tools/check_cpu_hcu_capture.py
A	tools/check_cpu_hcu_timeline.py
A	tools/check_cpu_token_budget.py
A	tools/check_launch_overhead.py
M	tools/check_precision_diagnostics.py
M	tools/check_profile_inference.py
A	tools/check_pyspy_sampling.py
A	tools/check_rope_cache.py
A	tools/check_rope_expanded.py
A	tools/check_rope_fp32_fused.py
A	tools/check_rope_fp32_fused_mlp.py
A	tools/check_rope_sdpa.py
A	tools/check_rope_sdpa_run.py
A	tools/cpu_token_budget.py
M	tools/diagnose_precision.py
A	tools/probe_rope_fusion_environment.py
M	tools/profile_inference.py
A	tools/profile_rope_expanded.py
A	tools/report_pyspy.py
A	tools/rope_fusion_artifacts.py
A	tools/run_rope_sdpa.py
A	tools/sample_cpu_hcu.py
A	tools/sample_pyspy.py
A	tools/timeline_report.py
```

## 本地验证结果

2026-10-30，本地 macOS CPU；张量检查使用 Python 3.12 / Torch 2.4.1，HIP=None。
无依赖模拟测试使用系统 Python 3.14。未安装/执行 Triton，无 ProGen2 全模型推理。

| 检查 | 结果 |
|---|---|
| check_rope_fp32_fused_mlp.py | 4 项通过；真实父类安装器、metadata、参数身份、Math 上下文、环境拒绝、异常传播 |
| check_precision_diagnostics.py | 6 项通过，含子进程及保存报告重算；原 --reference/logits 能力保持 |
| check_mlp_fusion.py | CPU 激活表达式审计通过；未执行设备 kernel |
| check_rope_fp32_fused.py --device cpu | 41 组源码模拟逐位一致，18 次模拟 Attention forward；无真实编译产物 |
| check_profile_inference.py | 21 项模拟测试通过 |
| check_module_report.py | 17 项模拟测试通过 |
| check_hierarchy_report.py | 18 项模拟测试通过 |
| check_compile_recording.py | 7 项通过 |
| check_compile_benchmark.py | 3 项模拟测试通过，验证记录在原计时区间外 |
| check_mlp_fp32_results.py | 6 项通过 |
| check_compile_manifest.py / check_compile_stage.py / check_compile_summary.py | 5 / 2 / 3 项通过 |
| 三个工具的 --help | Benchmark、Profiler、精度诊断入口均通过；--reference 存在 |
| AST / diff --check / 两父保存核对 | 通过；无未解决冲突、无删除的来源文件 |

合计 92 项 unittest 通过，另有上述 GELU 表达式与 RoPE 源码模拟。
首次精度诊断子进程因本地受限执行环境的 OpenMP 共享内存错误失败，
在允许共享内存的环境中原命令复跑 6 项全部通过；未改工具或测试来规避失败。
Torch 提示本地未安装可选 NumPy；这些检查未使用 NumPy。
CPU 结果不等于 HIP/DCU 编译、组合精度或性能验收。
