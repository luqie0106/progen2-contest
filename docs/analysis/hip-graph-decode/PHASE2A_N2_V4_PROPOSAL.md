# ProGen2 HIP Graph Phase 2A N2 数值门槛 v4 修订提案（供 lcr 审核）

- 提议人：本会话（DeepSeek 编码代理）
- 日期：2026-11-01
- 分支：`feat/hip-graph-decode`（当前 HEAD `9491194`，真实 DCU 复测结论 `PHASE2A_V3_STOP`）
- 状态：**提案，未实施**；待 lcr 批准后才改代码/重跑

---

## 0. 摘要

- v3 真实 DCU 复测唯一失败项是 **N2**（数值等价包络），B1/B8 均失败。
- 诊断结论：N2 失败是**统计功效不足**，不是 graph 引入了额外数值误差（证据见 §2）。
- 提案：把 N2 的「graph 尾部 ≤ control 尾部（**点估计**）」改为「graph 尾部 ≤ control 尾部的 **bootstrap 95% 置信上界**」。
- **不动** P0–P6、N1、L1–L6；**不放松**任何绝对数值 floor；只改 N2 的比较基准与样本量。

---

## 1. 问题：v3 N2 的定义与失败点

v3 N2 五条件（`|ref|≥1e-3` 过滤口径 + 全体 fraction + 近零绝对误差）：

| 统计量 | v3 判定 |
|---|---|
| 过滤 max ULP | `graph ≤ max(1, control)` |
| 过滤 p99 ULP | `graph ≤ max(1, control)` |
| fraction>1ULP（全体） | `graph ≤ control + 0.01` |
| 过滤 max 相对误差 | `graph ≤ max(1e-5, control)` |
| 近零 max 绝对误差 | `graph ≤ max(1e-6, control)` |

本轮失败点：
- B1 过滤 p99 ULP：graph **13.4** > control 11.7（超 1.7 ULP）；
- B8 过滤 max ULP：graph **272** > control 256（超 16 ULP）；
- B8 过滤相对误差：graph **3.10e-5** > control 2.04e-5（约 1.5×）。

---

## 2. 证据：是噪声，不是 graph 劣化

1. **per_trial 交错**（本轮原始数据）：B1 的 control/graph 各 trial max 为
   `[36,192,304,192,352,32,24,41]` vs `[40,160,496,157,64,38,24,40]`；B8 为
   `[1408,28672,2048,512,896,38912,1216,1280]` vs `[1065,16384,2560,320,1536,38912,1024,1280]`。
   两者有来有回、**无系统性"graph 更差"方向**。
2. **同 kernel 论证**：graph capture 的就是 eager 的 `fc_in→GELU→fc_out` 同一组 rocBLAS GEMM，
   replay 无法引入 eager 没有的数值路径；两者共享 `fc_out`（K=6144 `Cijk_S` 归约）的同一噪声分布。
3. **自相矛盾**：B1 的过滤 max ULP graph（157）**低于** control（192），但 p99（13.4）略高——
   说明没有一致的方向，只有采样波动。
4. **根因**：`fc_out` 逐位不确定（`per_op`：B1 max 112 ULP、B8 max 6144 ULP），使 control 与 graph
   都是对同一噪声分布的有限抽样；用 128 个样本的单次 max/p99 点估计互相比较，天然有高方差。

**结论**：N2 当前是"随机抽签"——v3 的历史 PASS 与本次 STOP 都是抽签结果，不是 graph 行为变化。

---

## 3. 提案：N2 v4（bootstrap 置信界替代点估计）

### 3.1 核心改动

对每个统计量 `S ∈ {过滤 max ULP, 过滤 p99 ULP, fraction>1ULP, 过滤 max 相对误差, 近零 max 绝对误差}`：

1. 收集 control 的 **per-run** S 值（128 个样本，当前只存 aggregate，需新增采集，见 §3.3）；
2. 对 control 的 128 个 S 值做 **bootstrap 重采样**（B=2000，固定 seed），得到 S 的抽样分布；
3. 取 **95% 分位 `U_95`** 作为"eager 自身误差的 95% 置信上界"；
4. **N2 通过条件**：`graph 的 S ≤ max(绝对floor, U_95)`。

保留现有绝对 floor（`max(1,…)`、`1e-5`、`1e-6` 等）作为 `U_95` 的下界，避免控制样本本身极小时上界过小。

**含义**：graph 只有在「超过 eager 自身误差的 95% 置信上界」时才判失败——这正是"等价性检验"
的正确表述，而不是"点估计比点估计大 1 ULP 就失败"。

### 3.2 样本量

- 提议 `ulp_trials 8 → 32`、`ulp_runs 16 → 32`（约 1024 样本/条件），收紧 bootstrap 上界。
- 具体取值待 lcr 定；这是**协议修订**（任务书 §3 冻结了 repeat，需批准）。

### 3.3 数据采集改动

- `numerical_phase` 需额外把 control/graph 每个 run 的 5 个统计量落盘（当前只落 aggregate
  `control_ulp`/`graph_ulp` 与 `per_trial` 的 max），供 bootstrap 复算。
- 原始 aggregate 仍保留，不删除（可复现性）。

### 3.4 决策框架（不变）

- 整体仍为 `PASS / STOP / INCONCLUSIVE` 三态（P5 的 INCONCLUSIVE 机制沿用）。
- N2 内部：`graph ≤ U_95` → PASS；`graph > U_95` → **STOP**（统计显著劣化）。
- 不新增"第 4 态"。

### 3.5 新增回归测试

- bootstrap 函数自测：小样本、固定 seed、已知分布的 95% 分位近似正确。
- 合成反例①：graph 统计量明显超 control（如 2×）→ N2 FAIL。
- 合成反例②：graph ≈ control（噪声量级内）→ N2 PASS。
- 合成反例③：control 样本缺失/过少 → 判 `INCONCLUSIVE`（不假 PASS）。

---

## 4. 冻结 / 不变项

- **P0–P6、N1、L1–L6 完全不变**。
- N2 的 5 个统计量定义**不变**；只改「比较基准」（点估计 → bootstrap 95% 上界）与样本量。
- **不放松**任何绝对 floor、不删除失败样本、不选择有利计时范围。

---

## 5. 风险与限制

- bootstrap 上界仍受 control 样本量限制；样本过少时上界偏保守（更易 PASS）——故用绝对 floor 兜底。
- 等价性检验固有 II 型错误（真实微小误差可能漏检）；但比"点估计 max≤max"更诚实、更稳定。
- **确定性化 `fc_out`（治本）不在本提案内**，建议作为独立方向另行评估；若获批可让 N2 退化为逐位一致。

---

## 6. 待 lcr 决定

1. 置信水平 α（95% vs 99%）；
2. bootstrap 次数 B 与样本量（`ulp_trials`/`ulp_runs`）；
3. 是否同步启动 `fc_out` 确定性化调查。

---

## 7. 结论

- **建议**：批准 N2 v4 后，按新协议重跑一次真实 DCU 复测，用 bootstrap 置信界重新判定 N2。
- **不批准**：维持 `PHASE2A_V3_STOP`，HIP Graph 方向不进入 27 层集成。
- 本提案**不改任何阈值数值、不伪造实验、不用旧数据冒充新数据**。
