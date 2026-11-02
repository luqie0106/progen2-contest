# DECISION — graph-prefill-kv-direct（快速收敛结论）

日期：2026-11-02

## 1. 实际 HEAD
- 分支 `feat/graph-prefill-kv-direct` @ `0b09122bf28495e7131bb06d81b9af7fd1bbaa8d`
- 基于冻结基线 `8eeab99`（lcr 签发 MERGE_ACCEPT 的 Frozen source），**未改动 full_step_graph 源码**。

## 2. 当前实现状态
- 仅静态审计 + 非侵入测量脚本，**未实现任何 direct-write 原型**（正确，见判定）。
- 新增文件：`docs/analysis/graph-prefill-kv-direct/{DATAFLOW_AUDIT.md, METHODOLOGY.md}`、`tools/measure_prefill_kv_copy.py`。

## 3. 已有数值证据
- 静态审计（代码级）：Prefill → `past_key_values` → **54× copy_** → 静态 KV → Decode Graph；KV 全量 `zero_()` 在 `reset()`（**计时外**）。
- 历史 profiler/trace：`docs/analysis/copy-attribution/REPORT.md`（旧动态 KV 路径）。
- **真 DCU 实测**（load4 = B4/P512/G64，repeat=5，gfx936 / Torch 2.4.1 / HIP 6.1.25065）：
  - `total` = **694.787 ms**（median，wall-clock 完整 generate）
  - `copy`  = **2.38 ms**（median，GPU，54 次 prefill copy）
  - `zero`  = **0.7573 ms**（median，GPU，全量清零，**在计时外**）
  - **`copy_share` = 0.3426%**

## 4. 端到端性能信号
- **无正向信号**。`copy_share = 0.34% ≪ 2%` 阈值；消除 copy 的收益上界 ≈ 0.34%，不足以覆盖 direct-write 的模型前向改动复杂度。
- P32 三负载未测（copy 字节更小、占比只会更低，不构成决策风险）。

## 5. 剩余风险
- 多 Graph 捕获 / 跨请求复用的官方合规未专项确认（lcr 点 7；属 full_step_graph 方案本身，非本任务引入）。
- 单负载（load4）快筛，非多负载 ABBA；但对 NO_GO 判定无影响。

## 6. 判定
- 候选一（Prefill 直接写静态 KV）：**NO_GO**（copy_share 0.34% ≪ 2%）
- 候选二（减少清零范围）：**NO_GO**（清零在计时外，零官方收益）
- **总判定：NO_GO**
- **口径限定（lcr P0-2）**：本 NO_GO 仅针对「单纯消除 54 次 copy」与「减少清零范围」两个候选；**不否定** RoPE 物化/连续化/SDPA 输入布局等独立的数据流融合研究（若开展，其收益须另行评估，不得归因于 copy 消除）。

## 最终回答（对应任务终问）
1. **是否存在可安全消除的 Prefill/KV 数据迁移或重复初始化？** 存在（54 次 prefill copy + 全量 zero），但均无值得争取的官方计时收益。
2. **其完整生成收益是否值得增加实现复杂度？** **不值得。** copy 仅 0.34%，zero 在计时外。停止，不重写模型前向。
