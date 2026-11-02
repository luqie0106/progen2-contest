# LCR 审核提交（终版）：graph-prefill-kv-direct — NO_GO 收口

> 任务：研究完整 Decode Graph 中 Prefill→Decode 的 KV 数据迁移、缓存初始化与状态维护是否存在可安全消除的冗余成本。
> 阶段：Phase 1 静态审计 + Phase 1B 真 DCU 快筛 + 补充闭合（P1-3/P1-5/九项）。未进入 Phase 2、未改模型前向。

## 0. 一句话结论

**存在 KV 冗余（54 次 prefill copy + 全量 zero），但 copy 仅占端到端 0.34%、zero 在官方计时外——均无值得争取的官方计时收益，NO_GO 成立且证据链完整。**

---

## 1. 判定

| 候选 | 判定 | 依据 |
|---|---|---|
| 候选一（Prefill 直接写静态 KV） | **NO_GO** | copy_share = 0.3426% ≪ 2% 阈值 |
| 候选二（减少清零范围） | **NO_GO** | 全量 zero 在 `reset()`（官方计时外），零官方收益 |
| **总判定** | **NO_GO** | 停止，不重写模型前向 |

**口径限定（lcr P0-2）**：本 NO_GO 仅针对「单纯消除 54 次 copy」与「减少清零范围」两个候选；**不否定** RoPE 物化/连续化/SDPA 输入布局等独立数据流融合研究（若开展，其收益须另行评估，不得归因于 copy 消除）。

---

## 2. 身份与提交清单

- 分支：`feat/graph-prefill-kv-direct`
- 冻结基线：`8eeab99b9ab9ba919e8bb9ece155f9de9e4dc266`（lcr 签发 MERGE_ACCEPT 的 Frozen source）
- 当前 HEAD：`f3877ad69b12acbaa5de15e1d18f45f230fda535`
- **源码改动：零**。相对基线 7 个文件全部为**新增**（`git diff --stat 8eeab99..HEAD` = 804 insertions / 0 deletions / 0 modified），full_step_graph / 模型 / benchmark 均未碰。

| 提交（新→旧） | 内容 |
|---|---|
| `f3877ad` | MEASUREMENT.md 写入补充闭合结果 + 测量命令 + 下一步 |
| `fd6b35b` | 文档口径订正（§0「待确认」、§1 与 §5 矛盾、头部陈旧、UPPER BOUND→局部上界、DECISION 范围限定）|
| `555a413` | 补充脚本补 stride/buffer 采集（lcr 第 2/7 项）|
| `e4f6e15` | 补充闭合脚本（CPU dispatch + kernel 计数 P1-3 + 无 reset 独立性 P1-5）|
| `cc9e898` | lcr CONDITIONAL_ACCEPT：5 条方法论修正 + MEASUREMENT.md + 审计措辞 |
| `e724560` | LCR 提交（NO_GO 6 字段报告）|
| `aa7681f` | DECISION.md（NO_GO）|
| `0b09122` | 修脚本 bug（`result` 变量名冲突）|
| `d6aa1ec` | 修脚本 bug（`_clear` 需 inference_mode）|
| `b0ed735` | Phase 1 静态审计 + 非侵入测量脚本 |

---

## 3. lcr CONDITIONAL_ACCEPT 5 条修正的落实

| # | 修正要求 | 落实 |
|---|---|---|
| P0-1 | NaN 毒化非充分/非必要 | METHODOLOGY.md §5.1；清零优化改判「不依赖 NaN 毒化」，且因计时外已 NO_GO |
| P0-2 | Copy 耗时 ≠ 严格收益上界 | 全文档统一为「局部上界（纯消除 54 copy）」；脚本 docstring 已改；DECISION 加口径限定 |
| P1-3 | GPU Event ≠ 端到端，需补 CPU dispatch + kernel 计数 | 补充脚本 A1（CPU dispatch）+ A3（profiler kernel 计数），已实测 |
| P1-4 | A/A 非固定最小可测效应 | METHODOLOGY.md §5.4；快筛 repeat=5，未引入 32 次重复/复杂统计 |
| P1-5 | Reset 计时外 ≠ 忽略请求独立性 | 补充脚本 Section B（无 reset 连续请求），已实测 |

---

## 4. Phase 1B 九项核对（全部闭合）

| # | lcr 要求 | 实测 |
|---|---|---|
| 1 | copy 次数 | **54**（27 层 × k/v）|
| 2 | 源/目标 shape、stride、dtype、device | 源 `(4,16,512,96)` **permute 非连续**（`k_contiguous=false`、`k_stride=[786432,96,1536,1]`）→ 目标 `(4,16,576,96)` **连续**（`k_contiguous=true`、`k_stride=[884736,55296,96,1]`），FP32 |
| 3 | copy 设备时间 | **2.38–2.42 ms**（三路一致）|
| 4 | CPU dispatch/launch | **0.9469 ms**（被 prefill GPU 掩盖）|
| 5 | 完整 generate 墙钟 | **694.787 ms** |
| 6 | copy kernel 数 | **54**（`direct_copy` elementwise）|
| 7 | 关键 buffer 地址 | `key_ptr` 27 + `value_ptr` 27（每层独立静态 buffer）|
| 8 | 原始测量数据 | 见 §5 |
| 9 | 运行环境 + 源码身份 | 见 §2 |

---

## 5. 关键测量结果

### 5.1 主测（`measure_prefill_kv_copy.py`，load4 B4/P512/G64，repeat=5）

| 指标 | 值 | 口径 |
|---|---|---|
| total | **694.787 ms** | wall-clock 完整 generate（官方计时口径）|
| copy | **2.38 ms** | GPU Event，54 次 prefill copy（设备时间）|
| zero | **0.7573 ms** | GPU Event，全量清零（**计时外**）|
| **copy_share** | **0.3426%** | copy_gpu / total_wall |

### 5.2 补充闭合（`measure_prefill_kv_supp.py`，load4，warmup=3）

| 项 | 值 |
|---|---|
| CPU dispatch（54 次 copy 纯调度） | **0.9469 ms**（≈17.5µs/copy，被 GPU 掩盖）|
| copy 设备时间（HIP Event） | **2.4194 ms** |
| copy 设备时间（profiler 合计） | **2.4155 ms** |
| 真实 copy kernel 数 | **54**（`profiler_total_kernel_count=109` = 54 launch 事件 + 54 kernel + 1 sync）|
| 无 reset 连续请求（同输入×2 / 跨输入） | **全 True**（均与参考一致）|

三路 copy 设备时间（2.38 / 2.42 / 2.42 ms）一致（~1.7% 抖动），结论稳健：即便 copy 放大 2 倍仍 0.68% ≪ 2%。

### 5.3 原始数据位置

- 主测：`results/kv-copy-load4.json`（+ `.log`，含 `identity` 字段）
- 补充：`data/graph-prefill-kv-direct/kv-copy-supp.json`（sha256 `29730a9558abd1fbb4c22ebe5aa777f18c552679aa94982abc6d36992b1240d6`）+ `.log`

---

## 6. 口径与限定

- `copy_share` = 设备 copy / 官方墙钟，是「纯消除 54 次 copy」的**局部上界**，非整体 fusion 收益上界（P0-2）。
- CPU dispatch 0.95ms 在 prefill→decode 关键路径上，但极小且被 GPU 执行掩盖（P1-3）。
- 快筛 repeat=5，非 A/A、非 ABBA（P1-4）；对 NO_GO 判定无影响。
- `zero` 在计时外，仅记录、不参与收益判定；无 reset 独立已实测（P1-5）。
- 单负载（load4）快筛，P32 三负载未测：copy 字节更小、占比只会更低，不构成决策风险。

---

## 7. 剩余风险

- 多 Graph 捕获 / 跨请求复用的官方合规未专项确认（属 full_step_graph 方案本身，非本任务引入）。
- 单负载快筛而非多负载 ABBA（NO_GO 结论下无需）。

---

## 8. 请 lcr 审的文件（按顺序）

1. `MEASUREMENT.md` —— 主测 + 补充闭合 + 九项核对 + 复现命令
2. `DECISION.md` —— NO_GO 判定 + 口径限定
3. `DATAFLOW_AUDIT.md` —— 数据流/布局/计时边界/清零位置的代码级审计
4. `METHODOLOGY.md` —— 5 条修正（§5）+ 初版框架（§1，已加「以 §5 为准」横幅）
5. 本文件 `LCR_SUBMISSION.md` —— 收口总报告
