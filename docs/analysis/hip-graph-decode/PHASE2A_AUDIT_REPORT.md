# ProGen2 HIP Graph Phase 2A v3 严格验收 —— 最终交付报告

- 审计员：本会话（DeepSeek 编码代理）
- 日期：2026-11-01
- 分支：`feat/hip-graph-decode`（`HEAD` = `e927194d5890145b2131ce4d83bba9085ccbfce7`）
- 报告位置：已提交至 `docs/analysis/hip-graph-decode/PHASE2A_AUDIT_REPORT.md`；工作产物（`STATIC_AUDIT.md`/`SERVER_COMMANDS.md`/`VALIDATE_phase2a_v3.py`）留在本地 `data/hip-graph-phase2a-audit/`（gitignore，未提交）

---

## 9.1 执行摘要

| 项 | 结论 |
|---|---|
| 本轮是否实际运行 DCU | **否**。本机无 DCU、无到服务器 `xdzs2026_b0651` 的 SSH 通道（会话已确立的事实）。 |
| 是否发生代码修复 | **实验/源码零改动**（`tools/phase2a_mlp_graph_bench.py`、模型代码、文档均未改）。仅修正了审计员自产的 `SERVER_COMMANDS.md` 命令包（跨粘贴变量丢失 bug），并新增审计脚本。未做任何 git commit。 |
| 实际运行 SHA | 本轮**无 DCU 运行**。审计针对的源码 HEAD = `e927194d5890145b2131ce4d83bba9085ccbfce7`（本地与 `origin/feat/hip-graph-decode` 一致）。 |
| 最终状态 | **BLOCKED**（Phase E/F/G 缺一次真实 DCU 复测，无法自行执行）。 |
| 是否允许进入下一阶段（Phase 2B/27 层） | **不允许**。v3 尚未被独立验证，`PROCEED_TO_27_LAYER` 不能签发。 |

**一句话结论**：静态审计（A–D）已完整完成且**未发现会假 PASS 的缺陷**；`--check` 23/23 通过；独立复算器已交叉校验。但 Phase 2A v3 的**性能/数值/生命周期结论尚未产生**，因为决定性的 DCU 复测未执行、我无权限执行——因此最终判定为 **BLOCKED**，等服务器 `result.json` 到位后才能在 PASS / STOP / INCONCLUSIVE 之间落定。

---

## 9.2 代码审计报告（A1–A4）

### A1 Git 与运行身份

| 项 | 值 | 状态 |
|---|---|---|
| 本地分支 | `feat/hip-graph-decode` | 已核实 |
| 本地 HEAD | `e927194d5890145b2131ce4d83bba9085ccbfce7` | 已核实 |
| `origin/feat/hip-graph-decode` | `e927194d5890145b2131ce4d83bba9085ccbfce7` | 已核实（与本地一致） |
| `origin/integration/fp32-optimized` | `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56` | 已核实 |
| `merge-base(HEAD, integration)` | `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56` | 已核实 |
| 工作区状态 | `## feat/hip-graph-decode...origin/feat/hip-graph-decode`；untracked 仅遗留 `rope_sdpa/submission/` | 已核实（`data/` 被 gitignore，未污染分支） |
| 实验脚本 SHA256 | `0EAE477FAA49B1C959435E0DBA23017D64D45CC583AC1D3F94BFA5BFCBB805C0` | 已核实 |
| PHASE2A_V3.md SHA256 | `A6C6CD2D36D156FBCE6C94D494F888C32E17B5702EC4D47AB7815FCA2C86A90F` | 已核实 |
| PHASE2A_RESULTS.md SHA256 | `D6B9D230A67CA8A28BAD6F06533EC8C0E75C6AC7CD506B939F8E9E45F5EE1409` | 已核实 |
| PHASE0_1.md SHA256 | `48A7F4C13A0850FB71160A2655A107CA80B9C4B048C8E43014786DDA595BF79C` | 已核实 |
| Torch / HIP / 设备 / Python | 文档称 2.4.1 / 6.1.25065 / `BW`(gfx936)；**服务器 `python -c` 待确认** | `NOT_VERIFIED` |

**身份一致性结论**：本地 HEAD == origin == `e927194`，与集成分支基点 `6587f9b` 一致。**矛盾不在 git**，而在文档自述：`PHASE2A_V3.md` §0 写"v3 已 PASS"，§5 写"复测证据尚未生成"；任务书亦称"v3 判定运行尚未执行"。→ 现有自报 PASS 一律按 `UNVERIFIED` 处理。

### A2 真实 MLP 实现（10 项全核验）

| # | 检查项 | 结论 |
|---|---|---|
| 1 | `fc_in→GELU→fc_out→dropout` | 是（`modeling_progen.py:236-241`） |
| 2 | dropout 恒等 | 是（`resid_pdrop=0.0` + eval；`config.json` 未覆盖） |
| 3 | FusedNewGELU 数学 | gelu_new，`tanh`、`enable_fp_fusion=False`（`gelu.py`/`triton_gelu.py`） |
| 4 | 必须 `inference_mode` | 是（`gelu.py:30-31` 否则抛错） |
| 5 | GELU 新分配输出 | 是（`torch.empty_like`，capture 期间走 graph 池，探针 §8.2 已实测） |
| 6 | fc_in/fc_out 权重 | `[6144,1536]`/`[1536,6144]`，含 bias，FP32 |
| 7 | 非连续输入 | GELU 对非连续抛错 → 输入必连续 |
| 8 | capture 含正确真实算子 | 是（`capture_graph` 内 `mlp(static_in)`） |
| 9 | 输出完整写入 | 代码级承接；运行时由 NaN 哨兵（N1/L1）验证（待复测） |
| 10 | capture 无 CPU/同步/随机副作用 | 是（`synchronize` 在 graph 上下文之外） |

### A3 四组对照（含代表性确认）

- G0/G1/G2/G3 共用同一 `mlp`、同一形状/dtype/device、等价数学路径；G2 `copy_→replay` 依赖由同流 FIFO 保证；Profiler 与计时分离；G3 仅作下界。全部成立。
- **代表性确认（新增跨文件核对）**：筛选脚本对 MLP 唯一改动 `mlp.act = FusedNewGELU(mlp.act).eval()`，与集成入口 `rope_fp32_fused_mlp/solution.py:27-28` 对 27 层 `ProGenMLP` 的替换**完全相同**（只换 `act`、forward 不变）→ Phase 2A 单层筛选 == 集成真实 MLP 路径。

### A4 `evaluate_gates()` 数据流

- 数据流：`time_group`→`timing`(原始)→`summarize_rounds`→`summary`→`evaluate_gates`→`gates`→`decision`。
- **缺失/NaN 安全**：`less_equal(a,b)=a<=b`，NaN/None 参与比较恒 False → gate **失败关闭**，不会假 PASS。
- **零分母**：P4d 仅报告；P6 除零会抛异常→实验失败（安全）。
- 每 gate 的源码位置/判定公式/边界/回归覆盖/误判路径见 `STATIC_AUDIT.md` §4–§6。

---

## 9.3 v3 门槛表

> "实际值/脚本判定/独立判定/证据" 四列因 **DCU 复测未执行** 均为 **N/A（未执行）**。阈值与公式来自已审计源码（不可因未执行而省略）。

| Gate | 阈值 | 实际值 | 脚本判定 | 独立判定 | 证据 |
|---|---|---|---|---|---|
| P0 | B1、B8 均测 | N/A | N/A | N/A | N/A |
| P1 | B1 `G2.host ≤ 0.90×G0.host` | N/A | N/A | N/A | N/A |
| P2 | B8 `G2.host ≤ 0.95×G0.host` | N/A | N/A | N/A | N/A |
| P3 | B1 `G3.host ≤ 0.60×G0.host` | N/A | N/A | N/A | N/A |
| P4 | B1 `G2.sync ≤ 0.90×G0.sync`；B8 `≤ 0.95×` | N/A | N/A | N/A | N/A |
| P4d | 仅报告 `kernel_activity(G2)/kernel_activity(G0)` | N/A | N/A | N/A | N/A |
| P5 | `graph_launch==calls` 且 `kernel_launch≤3×calls` 且 G3.sync `<0.80×`(B1)/`<0.90×`(B8) | N/A | N/A | N/A | N/A |
| P6 | G0/G2 `(p75-p25)/median ≤ 0.30` | N/A | N/A | N/A | N/A |
| N1 | replay 覆盖 NaN 哨兵（输出全有限） | N/A | N/A | N/A | N/A |
| N2 | `|ref|≥1e-3` ULP max/p99 ≤ max(1,ctrl)；fraction>1 ≤ ctrl+0.01；rel err ≤ max(1e-5,ctrl)；近零 abs ≤ max(1e-6,ctrl) | N/A | N/A | N/A | N/A |
| N3 | 逐算子（fc_in/GELU/fc_out）报告 | N/A | N/A | N/A | N/A |
| L1 | 哨兵覆盖 | N/A | N/A | N/A | N/A |
| L2 | `static_in/out` 指针稳定 | N/A | N/A | N/A | N/A |
| L3 | allocated 增长 ≤1 MiB 且 reserved ≤16 MiB | N/A | N/A | N/A | N/A |
| L4 | A→B→A + 交替在 eager 包络内 | N/A | N/A | N/A | N/A |
| L5 | capture 后 eager 在包络内 | N/A | N/A | N/A | N/A |
| L6 | B1/B8 交替各自在包络内 | N/A | N/A | N/A | N/A |

---

## 9.4 完整性能表（G0–G3 × B1/B8）

**未执行 DCU 复测，无原始数据。** 各项（Host/Event/Sync/Kernel activity/Memcpy activity/Kernel launch/Graph launch/Memcpy count）均为 **N/A**。不得引用历史 pilot 数字（`PHASE2A_RESULTS.md` §2）作为本轮结论。

---

## 9.5 数值报告（N2/N3）

**未执行 DCU 复测，无数值数据。** 逐算子根因（`fc_out` 的 K=6144 `Cijk_S` 归约非确定）属于历史定位，**未经本轮独立复测复核** → `NOT_VERIFIED`。

---

## 9.6 生命周期报告（L1–L6）

**未执行 DCU 复测，无生命周期数据。** 各项均为 N/A。

---

## 9.7 回归测试

| 项 | 结果 |
|---|---|
| 原有测试数量 | 23（`run_check()`：ULP 定义 4 + 门槛/生命周期 19） |
| 新增测试数量 | 0（本轮未改实验脚本；新增的是审计员独立复算器 `VALIDATE_phase2a_v3.py` 与其交叉校验 `TEST_validator.py`） |
| 通过/失败 | **23/23 PASS**，`{"status":"passed","failed":[]}`，退出码 0（已本地实跑） |
| 修复的 bug | 实验脚本 **0 个**；审计员自产命令包 **1 个**（跨粘贴 `$OUT` 变量丢失，已改为单条自包含命令） |
| 修复提交 | **无**（未 commit 任何实验代码；`data/` 被 gitignore） |

**覆盖矩阵（任务书 23 反例 ↔ `--check`）**：5/23 全覆盖、2/23 部分覆盖、其余未覆盖（详见 `STATIC_AUDIT.md` §7）。未覆盖项均属"失败关闭"（NaN/缺失→FAIL、除零→崩溃），不构成假 PASS，但如实标注，不声称全覆盖。

---

## 9.8 证据清单

| 项 | 值 |
|---|---|
| 审计对象 HEAD | `e927194d5890145b2131ce4d83bba9085ccbfce7` |
| 脚本 SHA256 | `0EAE477FAA49B1C959435E0DBA23017D64D45CC583AC1D3F94BFA5BFCBB805C0` |
| 协议 SHA256 | `A6C6CD2D36D156FBCE6C94D494F888C32E17B5702EC4D47AB7815FCA2C86A90F` |
| 产物目录 | `data/hip-graph-phase2a-audit/`（`STATIC_AUDIT.md`、`SERVER_COMMANDS.md`、`VALIDATE_phase2a_v3.py`、`TEST_validator.py`、本报告） |
| `result.json` | **未生成**（DCU 复测未执行） |
| 日志 | **无**（同上） |
| 完整命令 | `data/hip-graph-phase2a-audit/SERVER_COMMANDS.md` §1–§4 |
| 退出状态 | `--check` 退出码 0；DCU 复测未运行 |

---

## 9.9 风险与限制

- **已证实**：源码级 MLP 路径、四组对照设计、gate 判定公式、`le()` 失败关闭、`--check` 23/23、独立复算器忠实性（交叉校验一致）。
- **由实测推断（历史，本轮未复核）**：replay 有 2 个不可除的 int64-fill 固定开销、数值根因是 `fc_out`——均待本轮复测重验。
- **尚未验证**：v3 的性能（host/sync 比值）、数值包络、生命周期、`hipGraphLaunch` 计数——**全部缺 DCU 数据**。
- **口径限制（关键）**：`host/sync_us_per_call` 是**连续调用吞吐**指标，**不能**外推成真实 generate 循环"单层 MLP 与 Attention/Residual 交错"的单次延迟。故即便复测 PASS，也只是 `PROCEED_TO_INTERLEAVED_PROTOTYPE`（任务书 §G 情况一），**不自动进入 27 层**。
- **P4d 限制**：`kernel_activity` 排除 memcpy，P4d≠"fill+copy 全部设备成本"；设备活动求和可能重叠，不能当关键路径延迟。
- **P5 口径冲突**：脚本 fallback 允许 `weak_runtime_api_unobserved` 判 PASS；任务书要求"无法观测关键 API→证据不足、不得 PASS"。独立判定将采用更严规则（weak→INCONCLUSIVE）。

---

## 9.10 最终决策

**BLOCKED**

- 唯一可选结论中，本状态既非 PASS/STOP（无任何 DCU 数据可判）、也非 INCONCLUSIVE（并非"有数据但无法解读"，而是"决定性数据尚未产生且我无法自行产生"）。
- 阻塞条件：**需要用户在 DCU 服务器执行 `data/hip-graph-phase2a-audit/SERVER_COMMANDS.md` 并贴回 `result.json`**；本机无 DCU、无 SSH 通道。
- 下一步：用户提供服务器输出后，立即用 `VALIDATE_phase2a_v3.py` 独立复算（Phase F），再把最终决策从 BLOCKED 收敛为 `PHASE2A_V3_PASS / STOP / INCONCLUSIVE` 之一。

**反向核对（任务书 §10）**：本报告每一条"已核实"结论都能落到 `data/` 产物、`.git` ref、或已读源码；所有 DCU 依赖结论均已标 `N/A` 或 `NOT_VERIFIED`，未用历史 pilot 数字冒充本轮结论。
