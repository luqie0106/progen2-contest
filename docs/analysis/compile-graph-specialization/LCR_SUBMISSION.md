# LCR 审核提交：任务 #8 编译与 Graph 联合特化

> 目标：利用固定负载形状，在 Graph Capture 前完成编译特化，减少完整生成耗时。
> 基线：`integration/fp32-optimized@3321e466`。状态：**原型已提交，DCU 验证待跑**。

## 0. 一句话结论（当前）

候选 = 用 `torch.compile(inductor)` 编译**完整 Decode 子图 `_step()`**，再捕获进现有 Full-step Graph；对照 = 未修改的 `cross_module_gemm`。编译在 benchmark 未计时预热期触发。**原型已提交；GO/NO_GO 待 DCU 快筛定。**

## 1. 身份与提交

| 项 | 值 |
|---|---|
| 基线 | `3321e466a48562fc950f95c0ad7b91ebb06f97cc` |
| 分支 | `feat/compile-graph-specialization` |
| HEAD | `a3349b11eb63489d2286a09e69e3f77b5c884711`（已 push origin）|
| 提交 | `a3349b1`（候选 + 验证脚本）|
| 源码改动 | 仅新增 `compile_graph/solution.py` + `tools/verify_compile_graph.py`；不改 benchmark/输入/权重/FP32/集成源码 |

## 2. 编译方案

`compile_graph.Solution` 继承 `cross_module_gemm.Solution`（保留 Grouped QKV / Joint RoPE / Native MLP / Cross-module GEMM / Full-step Graph），仅在 `__init__` 增加：

```python
fn = self._step.__func__                       # 完整 Decode 子图（27 层 + greedy + 设备状态更新）
compiled = torch.compile(fn, backend='inductor', fullgraph=False, dynamic=False)
self._step = MethodType(compiled, self)        # 重新绑定，仍走原 _capture() 捕获
```

- **固定形状**：`dynamic=False`，按 (batch, capacity) 特化；换形状在各自预热期编译。
- **`fullgraph=False`**：Native MLP / Triton RoPE 是自定义 kernel（Dynamo 无法追踪），作为 graph break 保留原 kernel；其余可融合算子（LayerNorm / 残差 / softmax / reshape / dropout）交给 inductor 融合。
- **编译时机**：第一次 `_step()` 在 `_capture()` 的 3 次 dummy warmup（benchmark 未计时预热）触发编译；正式 `generate()` 计时期间只复用已编译+已捕获的图。
- **可选回退**：`PROGEN_COMPILE_GRAPH=original` 走未编译对照路径。

## 3. 验证协议（真实 BW DCU，待跑）

`tools/verify_compile_graph.py` 对 load1(B1)/load2(B8)/load3(B4-L32-G512)/load4(B4-L512-G64)，分别跑**对照** `cross_module_gemm` 与**候选** `compile_graph`，检查：

1. 完整 Token 一致性（`generate()` 输出 == 公开参考）。
2. Graph 捕获/回放（`graph_present`/`replay_calls`/`counter`/`position`）。
3. 每负载完整 `generate()` 墙钟（median，warmup=3、repeat=5）。

## 4. 判定与止损（拿到 DCU 结果后定）

| 结果 | 判定 |
|---|---|
| 编译失败 / 数值 `match≠True` / Graph 捕获失败 / RUN_EXIT≠0 | **NO_GO（编译不可用，立即停止，不做兼容性修复）** |
| 全对但单负载降时 <2%（相对对照） | **NO_GO（无收益，保留对照）** |
| 全对且单负载降时 ≥2% | **推进正式 ABBA** |

- 未优化负载回退 ≥1% → 停止或回退对应路径。
- 不修改 benchmark、公开输入、模型权重、FP32 数值要求；不重复 #5 数据流重组；不重新实现 Attention/RoPE/MLP/KV。

## 5. 待办（当前阻塞）

- DCU 验证指令已给出（对照组 `cross_module_gemm` + 候选 `compile_graph` 两轮）。
- 结果贴回后，我落 GO/NO_GO 并更新本报告。
