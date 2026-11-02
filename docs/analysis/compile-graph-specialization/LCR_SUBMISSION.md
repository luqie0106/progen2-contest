# LCR 审核提交（终版）：任务 #8 编译与 Graph 联合特化

> 目标：利用固定负载形状，在 Graph Capture 前完成编译特化，减少完整生成耗时。
> 基线：`integration/fp32-optimized@3321e466`。结论：**NO_GO（编译后端不支持该路径）**。

## 0. 一句话结论

候选 `torch.compile(inductor)` 编译 Decode 子图 `_step()`，在首次预热编译时**崩溃**：inductor 追踪到 Joint RoPE 的 Triton kernel（`_device_position_rotary`），其自定义 launch kwargs（`enable_fp_fusion/allow_flush_denorm/reorder_instr`）不被 Torch 2.4.1 的 inductor Triton launcher 支持，`TypeError: launcher() got an unexpected keyword argument 'enable_fp_fusion'`。按任务书止损条款「编译后端不支持该路径 → 立即停止，不开展大规模兼容性修复」，**NO_GO**。

## 1. 身份

| 项 | 值 |
|---|---|
| 基线 | `3321e466a48562fc950f95c0ad7b91ebb06f97cc` |
| 分支 | `feat/compile-graph-specialization` |
| HEAD | `e6518e7fb7b4a5969c0f1a6886099966e26f1a73` |
| 提交 | `a3349b1`（候选+验证脚本）、`e6518e7`（报告）|
| 源码改动 | 仅新增 `compile_graph/solution.py` + `tools/verify_compile_graph.py`；未改 benchmark/输入/权重/FP32/集成源码 |

## 2. 编译方案（已实现）

`compile_graph.Solution` 继承 `cross_module_gemm.Solution`，`torch.compile(self._step.__func__, backend='inductor', fullgraph=False, dynamic=False)`，编译在 `_capture()` 预热期触发，再捕获进 Full-step Graph。

## 3. 验证结果（真实 BW DCU，Torch 2.4.1 / HIP 6.1.25065）

### 对照组（cross_module_gemm，未修改基线）— 4/4 通过

| load | match | graph | state_ok | wall_ms（median）|
|---|---|---|---|---|
| load1 (B1/P32/G256) | True | True | True | 1807.478 |
| load2 (B8/P32/G256) | True | True | True | 2315.652 |
| load3 (B4/P32/G512) | True | True | True | 4300.93 |
| load4 (B4/L512/G64) | True | True | True | 650.385 |

（`RUN_EXIT=0`；sha256 `0371fbf0…` / `448b1103…`）

### 候选（compile_graph）— 首次预热编译失败

- `RUN_EXIT=1`
- 报错链：Native MLP（`PyCapsule.forward`）正常 graph-break → Dynamo 追踪进 Joint RoPE Triton kernel → `identify_mutated_tensors` 抛 `ValueError: Incorrect number of arguments passed to kernel` → inductor 生成的 launcher 调用带 `enable_fp_fusion=False` 等自定义 kwargs → `TypeError: launcher() got an unexpected keyword argument 'enable_fp_fusion'`。

## 4. 判定：NO_GO

编译后端（Torch 2.4.1 inductor + Triton 集成）不支持集成 Joint RoPE Triton kernel 的自定义 launch kwargs。修复需改动 RoPE 的追踪行为（`torch.compiler.disable` / 自定义算子包装）——属「大规模兼容性修复」且可能仍因 54 处 graph break 而无收益，按任务书「立即停止，不开展大规模兼容性修复」**NO_GO**。

- 未优化任何负载；未回退任何路径（候选从未成功生成）。
- 不自动修改 integration/main。

## 5. 请 lcr 审的文件

1. `compile_graph/solution.py` —— 候选（编译方案）
2. `tools/verify_compile_graph.py` —— 验证脚本（可复现）
3. 本文件 —— 终审报告
4. 原始日志：`data/compile-graph-specialization/candidate.log`（含完整 traceback）
