# LCR 审核提交：任务 #4 GPU 驻留生成控制路径

> 任务：直接实施 GPU 驻留生成控制路径，减少 Full-step Decode Graph 之外的 CPU 调度、同步与生成状态维护开销。
> 基线：`integration/fp32-optimized@3321e466`。结论：**NO_GO（无迁移）**。

## 0. 一句话结论

**现有 Graph 已覆盖全部 6 项生成控制操作，无可安全迁移且能带来端到端收益的关键路径；真实 DCU 验证 4/4 Token/Graph/状态正确，无回归。未修改任何源码。**

## 1. 身份与提交

| 项 | 值 |
|---|---|
| 基线 | `3321e466a48562fc950f95c0ad7b91ebb06f97cc`（integration/fp32-optimized tip）|
| 分支 | `feat/gpu-resident-generation` |
| HEAD | `3fa82de06b6198ea7db20e94acf215e9599d86f5`（已 push origin）|
| 提交 | `62d8f9d`（分析 + 验证脚本）、`3fa82de`（实测结果）|
| 源码改动 | **零**。仅新增 `docs/analysis/gpu-resident-generation/ANALYSIS.md` + `tools/verify_gpu_resident.py`，未碰 solution/model/benchmark |

## 2. 分析结论：6 项候选 → 现状（全设备端 / 已覆盖）

| 候选操作 | 现状（`full_step_graph._step()` 被捕获进 HIP Graph）|
|---|---|
| ① Token 选择与状态更新 | `index_select(-1, allowed_ids).argmax` → `index_copy_`/`copy_`，全 device tensor |
| ② Position 更新 | `_position.add_(1)`（0-dim device tensor）|
| ③ KV 有效长度更新 | `_visible.index_fill_(0, index, True)`（device bool mask）|
| ④ 每 Token H2D | 无（`allowed_ids` 等全在 device）|
| ⑤ GPU→CPU 同步 | 无（capture 成功即反证 `_step()` 内零 `.item()`/`.cpu()`/`.tolist()`）|
| ⑥ Replay 间 Python 调度 | `for _ in range(count-1): replay()` 异步 launch，CPU 全程跑在 GPU 前、被掩盖 |

**为何无可迁移收益**：`_step()` 已 100% 设备端；唯一剩余 CPU 开销是 `count-1` 次异步 `replay()`（G64 共 ~1ms），GPU 逐 token ~10ms（G64 共 ~630ms），完全被掩盖。唯一「迁移」手段（多 token 展开成单图）只削减已隐藏的 launch 开销、无端到端收益，且违反「不为减 Python 行数而增 kernel」。结果回读 `_tokens[:,:count].cpu().tolist()` 在生成结束后一次性完成，无逐 Token 回读。

## 3. 验证（真实 DCU，BW/gfx936，Torch 2.4.1，HIP 6.1.25065，warmup=3，repeat=5）

| load | match | graph | replay | counter | pos | state_ok | wall_ms（median，完整 generate）|
|---|---|---|---|---|---|---|---|
| load1 (B1/P32/G256) | True | True | 255 | 256 | 287 | True | 1802.204 |
| load2 (B8/P32/G256) | True | True | 255 | 256 | 287 | True | 2310.263 |
| load3 (B4/P32/G512) | True | True | 511 | 512 | 543 | True | 4373.381 |
| load4 (B4/L512/G64) | True | True | 63 | 64 | 575 | True | 634.013 |

- **完整 Token 一致**（4 负载全 `match=True`）✓
- **Graph 捕获/回放**（`graph_present=True`，`replay_calls`/`counter`/`position` 全对）✓
- 原始数据：`data/gpu-resident-generation/verify.json`（sha256 `99d815ff9cbb8a6c0e0c0694dbae4bd289d86560a278f26600d7f039ccf06c90`）+ `.log`

## 4. 判定

**NO_GO（无迁移）**：现有 Graph 已覆盖全部生成控制操作；按任务书「现有 Graph 已覆盖 → 明确记录并停止」条款，不产生候选、不进入 ABBA、不推进预合并。对照组 = 未修改的 `3321e466`（本任务无候选，故无「降时」可测；wall_ms 仅为基线记录）。

## 5. 补充要求落实

- **性能口径**：以每负载完整 `generate()` 墙钟为准（§3 wall_ms）；无候选 → 无 ≥2% 降时判断。
- **Graph 状态安全**：设备端 Tensor 维护生成状态，逐 Token 关键路径零 `.item()`/`.cpu()`/`.tolist()`（静态 + capture 成功双证）。
- **结果回读**：Token 在 GPU 上连续维护（`_tokens`），生成结束后一次性 `.cpu().tolist()`，`generate()` 返回格式不变。
- **验证范围**：B1/B8/B4-L512-G64 + Load3 全覆盖（§3）。
- **与 #1 协调**：仅生成状态与 Replay 间控制路径，未触及负载级执行计划选择。
- **执行效率**：最小检查，无大型 Profiling/重复审计/参数搜索。

## 6. 请 lcr 审的文件

1. `docs/analysis/gpu-resident-generation/ANALYSIS.md` —— 结论 + 6 项映射 + 实测
2. `tools/verify_gpu_resident.py` —— 最小验证脚本（可复现）
3. 本文件 —— 收口报告
