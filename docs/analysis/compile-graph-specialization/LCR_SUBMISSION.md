# LCR 审核提交（终版）：任务 #8 编译与 Graph 联合特化

> 目标：利用固定负载形状，在 Graph Capture 前完成编译特化，减少完整生成耗时。
> 基线：`integration/fp32-optimized@3321e466`。结论：**NO_GO（编译可行但无 ≥2% 端到端收益）**。

## 0. 一句话结论

`torch.compile(inductor)` 编译 Decode 子图**已跑通**（需先给 Joint RoPE 与 GELU 两个 Triton kernel 加 `torch.compiler.disable`），四负载 Token/Graph/状态全对；但端到端**无 ≥2% 降时**（最大 load2 仅 -1.35%，load3 反回退 +1.52%）。按止损条款 **NO_GO**。

## 1. 身份与提交

| 项 | 值 |
|---|---|
| 基线 | `3321e466a48562fc950f95c0ad7b91ebb06f97cc` |
| 分支 | `feat/compile-graph-specialization` |
| HEAD | `d775d5c3d403ccda021b24ef7c5f0c78fcdaa0f1` |
| 提交 | `a3349b1`（候选+脚本）、`e6518e7`/`23fe3a7`（报告）、`8c0eb3b`（RoPE disable）、`d775d5c`（GELU disable）|

## 2. 编译方案与修复

`compile_graph.Solution` 继承 `cross_module_gemm.Solution`，`torch.compile(self._step.__func__, backend='inductor', fullgraph=False, dynamic=False)`，编译在 `_capture()` 预热期触发。

两轮修复（inductor 不支持集成 Triton kernel 的定制 kwarg `enable_fp_fusion` 等）：
1. `full_step_graph/kernel.py` 的 `apply_joint_position`（Joint RoPE）→ `@torch.compiler.disable`。
2. `mlp_fusion/triton_gelu.py` 的 `fused_gelu`（GELU）→ `@torch.compiler.disable`。

两者在 eager 路径行为不变（仅 Dynamo graph-break），对照组不受影响。

## 3. 验证结果（真实 BW DCU，Torch 2.4.1 / HIP 6.1.25065，warmup=3、repeat=5）

| load | 对照 wall_ms | 候选 wall_ms | 降时 | match/graph/state |
|---|---|---|---|---|
| load1 (B1/P32/G256) | 1807.478 | 1796.704 | **-0.60%** | 全 True |
| load2 (B8/P32/G256) | 2315.652 | 2284.438 | **-1.35%** | 全 True |
| load3 (B4/P32/G512) | 4300.93 | 4366.472 | **+1.52%** | 全 True |
| load4 (B4/L512/G64) | 650.385 | 653.162 | **+0.43%** | 全 True |

- 对照 sha256 `0371fbf0…`；候选 sha256 `50aba6c3…`；RUN_EXIT=0。
- 候选 4/4 `match=True`、`graph_present=True`、`state_ok=True`（编译数值正确、Graph 捕获/回放正常）。

## 4. 判定：NO_GO

- 无任一负载 ≥2% 降时（阈值未触及）；load3 回退 +1.52% ≥1%（命中「回退 ≥1% → 停止」）。
- **根因（无收益）**：禁用 RoPE/GELU 后 decode 路径每层 ≈3 个 graph break（RoPE、GELU、native fc_out），27 层 ≈81 break；inductor 只能融合 LayerNorm/softmax/残差/dropout 等胶水算子，GEMM/SDPA/RoPE/MLP 要么已是定制 kernel、要么降回同一 rocBLAS，**无实际可融合的 GPU 执行成本**，graph-break 开销在 load3/load4 略损。

- 未优化任何负载；不回退任何路径（候选不改集成路径，control 为最终保留项）。
- 不自动修改 integration/main。

## 5. 请 lcr 审的文件

1. `compile_graph/solution.py` —— 候选
2. `full_step_graph/kernel.py` + `mlp_fusion/triton_gelu.py` —— 两处 `torch.compiler.disable`
3. `tools/verify_compile_graph.py` —— 验证脚本
4. 本文件 —— 终审报告
5. 原始日志：`data/compile-graph-specialization/{control,candidate3}.{json,log}`
