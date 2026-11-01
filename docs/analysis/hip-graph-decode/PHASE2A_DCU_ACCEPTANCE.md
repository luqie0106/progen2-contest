# ProGen2 HIP Graph Phase 2A v3 —— 真实 DCU 验收报告

- 审计员：本会话（DeepSeek 编码代理）
- 日期：2026-11-01
- 分支：`feat/hip-graph-decode`，运行 HEAD = `406a4a020e14920d1075d5291cb3f8335f89c943`（含 P5 修复 `2fdf58c`）
- 运行脚本 SHA256：`694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B`
- 环境：Torch 2.4.1 / HIP 6.1.25065 / 设备 `BW`(gfx936) / Python 3.10.16

---

## 1. 执行摘要

| 项 | 结论 |
|---|---|
| 真实 DCU 运行 | **已执行**，`RUN_EXIT=0`，B1/B8 的 G0/G1/G2/G3 + N1–N3 + L1–L6 全部跑完 |
| 最终判定 | **`PHASE2A_V3_STOP`**（必要门槛 N2 数值等价包络不满足） |
| 失败门槛 | 仅 `N2_ulp_within_eager_control_envelope`（B1、B8 均失败） |
| 性能门槛 | P0–P6 全过；P5 为 **strict**（`hipGraphLaunch` 观测到 20==calls） |
| 生命周期 | L1–L6 全过 |
| 是否允许进入下一阶段 | **不允许**（数值门槛未过，即 STOP） |

---

## 2. 原始证据清单

| 项 | 值 |
|---|---|
| result.json | `/root/hip-graph-phase2a-v3-audit-20261101T185030Z/result.json` |
| result.json SHA256 | `0bea5ff764167bc02eab23e50b110ba3e52dda76f1204850e8396e665a25ad2b` |
| run.log SHA256 | `a34a848ee2b0bd7b75ea2b276141ff253606105b1420584d906d9b8b493e90d6` |
| 权重 sha256 前缀 | `3adfa1ddc25260b1540f34a087ee2e1be38659633fb723d80350483d7baba2b0`（与协议一致） |
| 进程退出码 | 0 |
| `timing` 原始轮次 | 10 轮 × 4 组 × 2 形状，已保留 |

---

## 3. 全部门槛（脚本判定 vs 独立判定）

独立复算从原始 `timing` 轮次重算中位数（抽查 B1-G0/B8-G2 等均与 summary 一致），并从 `numerical`/`lifecycle`/`cross_shape`/`profiler` 独立重判每门。**16 门全一致，无 VALIDATOR_MISMATCH。**

| Gate | 阈值 | 实际值 | 脚本 | 独立 | 证据 |
|---|---|---|---|---|---|
| P0 | B1、B8 均测 | 已测 | ✅ | ✅ | result.json |
| P1 | B1 G2.host ≤ 0.90×G0 | 90.49 / 177.28 = **0.510** | ✅ | ✅ | timing |
| P2 | B8 G2.host ≤ 0.95×G0 | 93.94 / 183.45 = **0.512** | ✅ | ✅ | timing |
| P3 | B1 G3.host ≤ 0.60×G0 | 81.06 / 177.28 = **0.457** | ✅ | ✅ | timing |
| P4 | B1 sync ≤0.90×；B8 ≤0.95× | **0.758 / 0.806** | ✅ | ✅ | timing |
| P4d | 报告 kernel_activity(G2)/G0 | B1 **1.1312**、B8 **1.1636** | 报告 | 报告 | profiler |
| P5 | graph_launch==calls 且 kernel≤3/call 且 G3.sync<0.80/0.90 | **strict**：20==20、2/call、0.7502/0.7865 | ✅ | ✅ | profiler |
| P6 | IQR/median ≤ 0.30 | B1≈0.003、B8 G2≈0.052 | ✅ | ✅ | timing |
| N1 | 输出全有限 | true | ✅ | ✅ | numerical |
| **N2** | ULP/相对/近零包络 | **B1 p99 13.4>11.7；B8 max 272>256、rel 3.10e-5>2.04e-5** | ❌ | ❌ | numerical |
| N3 | 逐算子报告 | fc_out 不确定 | 报告 | 报告 | per_op |
| L1 | 哨兵覆盖 | true | ✅ | ✅ | lifecycle |
| L2 | 指针稳定 | true | ✅ | ✅ | lifecycle |
| L3 | allocated≤1MiB 且 reserved≤16MiB | 0 / 0 B | ✅ | ✅ | lifecycle |
| L4 | A→B→A + 交替包络 | 通过 | ✅ | ✅ | lifecycle |
| L5 | capture 后 eager 包络 | 通过 | ✅ | ✅ | lifecycle |
| L6 | B1/B8 交替包络 | 通过 | ✅ | ✅ | cross_shape |

---

## 4. 性能（median，µs）

| 组 | B1 host | B1 sync | B8 host | B8 sync |
|---|---:|---:|---:|---:|
| G0 Eager | 177.28 | 177.36 | 183.45 | 183.53 |
| G1 Eager+copy | 187.21 | 187.29 | 197.30 | 197.39 |
| G2 Graph+copy | 90.49 | 134.42 | 93.94 | 147.98 |
| G3 replay-only | 81.06 | 133.06 | 82.97 | 144.35 |

Profiler（G2，每 call）：`hipGraphLaunch`=1、`hipLaunchKernel`=2（即 2 个 int64-fill 固定开销）、`hipMemcpyAsync`=1（B1/B8）；G0 eager = 4(B1)/6(B8) kernel + 2(B1)/0(B8) memcpy。设备侧 G2/G0 = 1.1312(B1)/1.1636(B8)。

---

## 5. 数值（N1–N3）

- **N1**：replay 覆盖 NaN 哨兵、输出全有限（两形状）→ PASS。
- **N2**：失败，见下表（|ref|≥1e-3 过滤口径）：

| 形状 | 项 | control | graph | 判定 |
|---|---|---|---|---|
| B1 | 过滤 max ULP | 192 | 157 | ✅ |
| B1 | 过滤 p99 ULP | 11.7 | **13.4** | ❌ |
| B1 | 过滤 rel err | 1.243e-5 | 1.052e-5 | ✅ |
| B8 | 过滤 max ULP | 256 | **272** | ❌ |
| B8 | 过滤 p99 ULP | 4.0 | 4.0 | ✅ |
| B8 | 过滤 rel err | 2.044e-5 | **3.099e-5** | ❌ |

- **N3**（逐算子 16 次）：`fc_in` 逐位稳定、`GELU` 逐位稳定、`fc_out` **不确定**（B1 max 112 ULP、B8 max 6144 ULP）。

---

## 6. 生命周期（L1–L6）

全部通过：NaN 哨兵被覆盖；`static_in/out` 指针 1000 次 replay 前后不变；显存增长 0/0 B；A→B→A 与 eager/graph 交替 50 次在 eager 包络内；capture 后 eager 在包络内；B1/B8 交替各 10 次各自在包络内（B1 max 48 ULP、B8 max 96 ULP）。

---

## 7. 根因与结论

**根因**：`fc_out`（K=6144 addmm + `Cijk_S` 归约）逐位不确定，使 N2 的「graph ULP 尾部 vs eager 自身 ULP 尾部」比较成为**随机抽签**。本轮抽中超限：
- B1 过滤 p99 ULP：graph 13.4 > control 11.7（超 1.7 ULP）；
- B8 过滤 max ULP：graph 272 > control 256（超 16 ULP）；过滤相对误差 graph 3.10e-5 > control 2.04e-5（约 1.5×）。

**最终决策：`PHASE2A_V3_STOP`。**

- 性能（host −49%、净 sync −24%/−19%）、replay 真实性（`hipGraphLaunch` 严格观测）、生命周期均通过，但**数值等价包络不通过**，按冻结协议即 STOP。未改阈值、未删样本、未用旧数据。
- **与仓库自报 "v3 PASS"（`e927194`）矛盾**：本轮全新复测给出 STOP，之前的 PASS 未能复现。原因即 `fc_out` 非确定使 N2 无法稳定通过。
- 即便未来 PASS，也只建议 `PROCEED_TO_INTERLEAVED_PROTOTYPE`，**不进入 Phase 2B/27 层集成**。

**区分**：性能/运行时/生命周期 = `VERIFIED`；数值包络 = `VERIFIED 失败`；此前自报 PASS = `未复现`。
