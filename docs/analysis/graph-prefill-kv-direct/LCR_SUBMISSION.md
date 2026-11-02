# LCR 审核提交：graph-prefill-kv-direct

> 任务：研究完整 Decode Graph 中 Prefill→Decode 的 KV 数据迁移、缓存初始化与状态维护是否存在可安全消除的冗余成本。
> 阶段：快速收敛（Phase 1 静态审计 + 真 DCU 轻量快筛），未进入正式 ABBA。

## 结论：NO_GO

---

## 1. 实际 HEAD
- 分支：`feat/graph-prefill-kv-direct`
- 冻结基线：`8eeab99`（`MERGE_DECISION.md` 的 Frozen source，lcr 签发 MERGE_ACCEPT）
- **未改动 full_step_graph 源码**；仅新增审计文档 + 非侵入测量脚本。

## 2. 当前实现状态
- 仅静态审计 + 非侵入测量脚本，**未实现 direct-write 原型**（正确，因 NO_GO）。
- 新增文件：`docs/analysis/graph-prefill-kv-direct/{DATAFLOW_AUDIT.md, METHODOLOGY.md, DECISION.md}`、`tools/measure_prefill_kv_copy.py`。

## 3. 已有数值证据

**静态审计（代码级）**：
- 数据流：`Prefill → past_key_values → 54× copy_ → 静态 KV → Decode Graph`。
- 计时边界：KV 全量 `zero_()` 在 `reset()`；benchmark 计时只包 `generate()`（`reset()` 在计时前）→ **zero 在计时外**。
- 历史 profiler/trace：`docs/analysis/copy-attribution/REPORT.md`（旧动态 KV 路径的搬运归因）。

**真 DCU 快筛**（load4 = B4/P512/G64，repeat=5，gfx936 / Torch 2.4.1 / HIP 6.1.25065）：
| 指标 | 值 | 口径 |
|---|---|---|
| total | **694.787 ms** | median，wall-clock 完整 generate |
| copy | **2.38 ms** | median，GPU，54 次 prefill copy |
| zero | **0.7573 ms** | median，GPU，全量清零（**计时外**） |
| **copy_share** | **0.3426%** | copy / total |

## 4. 端到端性能信号
- **无正向信号**：`copy_share = 0.34% ≪ 2%` 阈值；消除 copy 的收益上界 ≈ 0.34%，不足以覆盖 direct-write 模型前向改动复杂度。
- P32 三负载未测（copy 字节更小、占比只会更低，不构成决策风险）。

## 5. 剩余风险
- 多 Graph 捕获 / 跨请求复用的官方合规未专项确认（lcr 点 7；属 full_step_graph 方案本身，非本任务引入）。
- 单负载（load4）快筛，非多负载 ABBA；但对 NO_GO 判定无影响。

## 6. 判定（GO / NO_GO / BLOCKED）
- 候选一（Prefill 直接写静态 KV）：**NO_GO**（copy_share 0.34% ≪ 2%）
- 候选二（减少清零范围）：**NO_GO**（清零在计时外，零官方收益）
- **总判定：NO_GO**

---

## 附：任务终问回答
1. **是否存在可安全消除的 Prefill/KV 数据迁移或重复初始化？** 存在（54 次 prefill copy + 全量 zero），但均无值得争取的官方计时收益。
2. **其完整生成收益是否值得增加实现复杂度？** **不值得。** copy 仅 0.34%，zero 在计时外。停止，不重写模型前向。
