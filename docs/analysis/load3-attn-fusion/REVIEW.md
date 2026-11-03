# 审核报告：Load3 Attention 数据流融合 — NO_GAIN 收口 + 方案修改提案

提交人：性能工程师（本会话）。审核人：lcr。

## 0. 结论速览

- 原方案（attention 周边 dataflow）**NO_GAIN 收口**：无真实冗余候选，未改动运行时代码。
- **方案修改**：原 scope 结构上限 <1%，≥3% 晋级线在 scope 内物理不可达；建议把优化面迁到
  **joined GEMM 权重复用（47%）、fc_out（27%）、attention KV 读（19%）**，三者均超出原任务约束，
  需 lcr 审核授权后再实施。
- 分支 `exp/load3-attn-fusion`，基线 `60357ffb`，收口 commit `675c232`，本报告为待审提案。

## 1. 原任务执行结果（已完成）

目标：Load3（B4/L32/G512，capacity=544）Math SDPA 周边数据流，找冗余 Copy/中间张量写回。

**关键确认：Graph Dataflow Fusion 已覆盖 capacity=544/576。**
`graph_dataflow_fusion/solution.py:16` 预编译 `(4,544)`/`(4,576)`；`apply_rope_cache` 对 capacity
无门槛，K/V 直写 `_keys/_values`。唯一被 288 门槛限制的是 `attention_cap288` 的 Triton 融合
Attention kernel，与 RoPE/KV 直写无关——不存在「288 专属优化没铺到 544/576」的缺口。

6 项检查结论：Q/K/V 准备为 view、KV 写入为直写、attn out→out_proj 为 view；唯一 copy 是
SDPA 输出 `.contiguous()`（= 已失败的 graph-elementwise-fusion，禁止重复）+ q 非连续的隐式
copy（~24KB/layer）。→ 无候选 → 依规则停止。

## 2. 优化上限分析（方案修改的依据）

Load3 每 decode 步（~8.5ms）数据移动拆解：

| 来源 | 每步量 | 占比 |
|---|---:|---:|
| joined GEMM 权重读（66MB×27，静态复用 512 步） | ~1.78 GB | ~47% |
| fc_out 权重读（37.7MB×27，静态） | ~1.02 GB | ~27% |
| attention KV 读（26.7MB×27） | ~0.72 GB | ~19% |
| out_proj 权重读 | ~0.25 GB | ~7% |
| **attention 周边全部 copy（本任务 scope）** | **~1–2 MB** | **~0.03%** |

→ 本任务 scope 能消除的 copy 合计 ~0.03%，即便全消也只有 ~0.1%，离 3% 差两个数量级。
**≥3% 只能来自三个大头，而它们被原任务「不重写 Attention/GEMM」约束排除。**

## 3. 方案修改提案（待 lcr 授权）

按占比与「权重完全静态、跨 512 步复用」这一事实，推荐顺序：

### 3.1 方向 A：joined GEMM 权重复用（~47%，最推荐）
- 现状：`_joined_projection` → Inductor max-autotune `F.linear(x, W)`，`W=[10752,1536]`=66MB/层，
  27 层共 1.78GB，**权重静态、全程复用**，但每步仍从 HBM 重读。
- 机会：若当前 Triton kernel 的权重 L2 命中率低，通过权重分块/调度提高 L2 驻留，可显著降 HBM 读。
- 约束冲突：属「GEMM 调度」，原任务禁止「重新开发 GEMM」；需解禁。
- 前置：先 profiler 确认当前 joined GEMM 的权重读带宽与 L2 命中率——若已近饱和则空间小，避免
  重蹈 compiled-decode-tail「微基准 10–19% 但全模型 NO_GAIN」覆辙。

### 3.2 方向 B：fc_out 权重复用（~27%）
- 同 3.1，native MLP fc_out GEMM `[1536,6144]`=37.7MB/层，静态复用。

### 3.3 方向 C：attention KV 读（~19%）
- 现状：Math SDPA 每步全量读 K/V，中间 attn `[B,H,1,544]` 写回 HBM。
- 机会：flash-style 融合 kernel（K/V 一次读入 SRAM、attn 不落 HBM）省 HBM 往返；或 KV 量化。
- 约束冲突：属「Attention kernel 重写」+ 违反 FP32；需解禁。风险最高（数值一致门槛）。

## 4. 风险与未验证项

1. 备选 Load2/B8「无 batch 低效」为代码推理，未实测（需 B1 vs B8 每 token 设备时间对比确认）。
2. 本收口为静态分析，未做 DCU 实测（规则允许：无候选则停止）。
3. 方向 A/B/C 的「实际空间」均需一次针对性 profiler 确认，不能凭占比直接推定收益。

## 5. 待 lcr 决策

1. 是否接受本任务的 NO_GAIN 收口？
2. 是否授权方向 A（joined GEMM 权重复用）为下一实验？若非，指定 A/B/C 之一或关闭。
