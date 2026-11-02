# GPU 驻留生成控制路径 — 分析结论（任务 #4）

> 基线：`integration/fp32-optimized@3321e466`；分支 `feat/gpu-resident-generation`。
> 结论：**现有 Graph 已覆盖全部生成控制操作，无可安全迁移且能带来端到端收益的关键路径 → NO_GO（无迁移）。**

## 1. 控制路径现状（代码级核查）

集成入口 `cross_module_gemm` 继承 `full_step_graph.Solution` 的控制路径（`generate()`/`_allocate()`/`_capture()`/`reset()`/`_clear()`）；`cross_module_gemm` 仅用 AST 改写 `_step()` 里的两条 GEMM 表达式，控制流不变。逐 Token Replay 的生成控制全部在**设备端 Tensor 操作**内完成：

| 任务候选 | 现状 |
|---|---|
| ① Token 选择与状态更新 | `_step()`：`logits.index_select(-1, allowed_ids).argmax` → `index_select(0, choice)` → `_tokens.index_copy_` / `_input.copy_`（全 device tensor）|
| ② Position 更新 | `self._position.add_(1)`（0-dim device tensor）|
| ③ KV 有效长度更新 | `self._visible.index_fill_(0, index, True)`（device 布尔 mask）|
| ④ 每 Token H2D | 无。`allowed_ids`（baseline L51，`device=self.device`）、`_input`/`_tokens`/`_position`/`_counter`/`_visible` 均为 device tensor |
| ⑤ GPU→CPU 同步 | 无。`_step()` 若含 `.item()`/`.cpu()`/`.tolist()` 会导致 capture 失败；集成已成功 `FULL_STEP_GRAPH_CAPTURED`，即证明 capture 路径内零同步 |
| ⑥ Replay 间 Python 调度 | `for _ in range(count-1): self._graph.replay()`（异步 launch，无同步）|

## 2. 为何无可迁移收益

- `_step()` 已 100% 设备端；Graph capture 成功本身即反证其中无 GPU→CPU 同步。
- 唯一剩余 CPU 操作是 `count-1` 次 `replay()` 异步 launch（~10–20µs/次，G64 共 ~1ms），而 GPU 逐 token ~10ms（G64 共 ~630ms），**CPU 全程跑在 GPU 前、被完全掩盖**。
- 唯一「迁移」手段是把多 token 展开成单次更大的 Graph（减少 launch 次数）：不减少 GPU 执行时间，只削减已隐藏的 CPU launch 开销，**无端到端收益**，且违反「不要为减 Python 行数而增加 kernel」。
- 结果回读 `self._tokens[:,:count].cpu().tolist()` 在生成结束后一次性完成，符合「允许生成结束后必要转换与同步」，无逐 Token 回读。

## 3. 判定

**NO_GO（无迁移）**：现有 Graph 已覆盖全部生成控制操作，无 GPU→CPU 同步、无逐 Token H2D、无 Python 读设备状态决定计算；唯一剩余 CPU 调度已被 GPU 执行掩盖。未修改任何源码。

## 4. 验证结果（真实 DCU，已实测）

`tools/verify_gpu_resident.py`（BW/gfx936，Torch 2.4.1，HIP 6.1.25065，warmup=3，repeat=5）：

| load | match | graph | replay | counter | pos | state_ok | wall_ms（median）|
|---|---|---|---|---|---|---|---|
| load1 (B1/P32/G256) | True | True | 255 | 256 | 287 | True | 1802.204 |
| load2 (B8/P32/G256) | True | True | 255 | 256 | 287 | True | 2310.263 |
| load3 (B4/P32/G512) | True | True | 511 | 512 | 543 | True | 4373.381 |
| load4 (B4/L512/G64) | True | True | 63 | 64 | 575 | True | 634.013 |

- 完整 Token 一致（4 负载全 `match=True`）✓
- Graph 捕获/回放正常（`graph_present=True`，`replay_calls`/`counter`/`position` 全对）✓
- 原始数据：`data/gpu-resident-generation/verify.json`（sha256 `99d815ff9cbb8a6c0e0c0694dbae4bd289d86560a278f26600d7f039ccf06c90`）
- 坐实结论：控制路径已在 GPU 上连续维护生成状态，无逐 Token 回读/同步，正确性无回归；各负载墙钟仅作基线记录（无候选 → 无「降时」可测）。
