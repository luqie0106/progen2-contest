# RoPE FP32 Fusion + custom GELU 组合

分支：`exp/rope-fp32-fused-mlp`。入口：`rope_fp32_fused_mlp/solution.py`。
代码集成不代表组合精度或性能验收成功。本轮未运行服务器、完整模型或正式 Benchmark。

## 运行时

继承 `rope_fp32_fused.solution.Solution`，完成原初始化后，仅将实际
`ProGenMLP.act` 替换为原 MLP 分支的 `FusedNewGELU`。不修改 GELU 数值公式、
Linear/GEMM、RoPE kernel、生成接口、权重、原生动态 KV 或 FP32 参数加载。
不安装 KV 优化，也不启用 compile-gelu/compile-mlp。

组合入口默认且只接受 SDPA Math、native QKV、custom-gelu、float32。
对应环境变量为 `PROGEN_ATTENTION_BACKEND`、`PROGEN_QKV_LAYOUT`、
`PROGEN_MLP_VARIANT`、`PROGEN_MLP_DTYPE`；显式冲突设置在模型加载前报错。
不修改进程环境；旧入口原有 sdpa-auto 默认行为不变。

依赖沿用原 RoPE 与 GELU：HIP PyTorch、厂商 Triton、Transformers/Tokenizers
及题目模型资产。构造 GELU 时延迟导入 Triton；缺失依赖或激活公式不同直接报错，
不静默回退。组合入口不导入 `mlp_fusion.solution` 或 `torch_compile`。

最终 `ROPE_FP32_FUSED_MLP_METADATA` 保留父类 RoPE/SDPA 字段，并记录
`mlp_variant`、`mlp_dtype`、实际安装数量与 `mlp_fusion_installed`。
父类初始化期间也会打印原 `ROPE_SDPA_METADATA`，其 MLP 安装数量为 0、
安装状态为 false；这是安装前快照，最终状态以组合 metadata 为准。

## 本地检查

```bash
python tools/check_rope_fp32_fused_mlp.py
python tools/check_mlp_fusion.py
local_checks=$(mktemp -d)
python tools/check_rope_fp32_fused.py --device cpu --output "$local_checks/rope"
python tools/check_precision_diagnostics.py
python tools/check_compile_recording.py
python tools/check_compile_benchmark.py
python tools/check_profile_inference.py
python tools/check_module_report.py
python tools/check_hierarchy_report.py
git diff --check
```

组合检查替换重量级模型加载与 Triton 导入，执行真实 RoPE/SDPA 安装器及 GELU
包装器，核对 metadata、参数身份、Math 上下文、环境拒绝和错误传播。
它不执行 GELU/RoPE 的 HIP kernel，也不是全模型数值或性能验收。
Benchmark 测试使用模拟时钟及输出，不运行正式 Benchmark。

## 后续 DCU 验证

由用户另行执行，本轮不启动：

1. 在目标 HIP/Triton 环境检查 GELU 张量、RoPE 产物及实际输入布局。
2. 完整四负载组合生成与 public reference、FP32 baseline 核对；
   另以 `--reference rope_fp32_fused` 核对现有 fused 对照，保留 logits 报告。
3. A=现有 `rope_fp32_fused`，B=组合入口，固定 Math/native/FP32，
   通过无 Profiler ABBA 测试评估新增 GELU 的收益。
4. 正式入口记录仍使用原 `run_recorded_test.sh`，与开发 Benchmark 分开。

原 `tools/run_mlp_fp32.sh` 和其汇总器固定比较 baseline/mlp_fusion，
仅用于原 MLP 实验，不能直接用于组合 ABBA；该工具未被改写。
GELU 的乘法链与 libdevice tanh 不保证原公式逐位一致，
不得由单项历史结果推断组合 logits、Token 一致或性能收益。

源提交、冲突审查及完整文件清单见 [合并审查](MERGE_REVIEW.md)。
