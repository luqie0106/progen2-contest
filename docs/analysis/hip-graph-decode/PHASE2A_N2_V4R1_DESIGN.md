# N2 v4-R1 协议设计 + 数据结构/数值路径核查 + 离线功效分析（响应 lcr REJECT）

- 提议人：本会话（DeepSeek 编码代理）
- 日期：2026-11-01
- 分支：`feat/hip-graph-decode`（当前 HEAD `3d1934d`）
- 状态：**研究/设计材料，未实施、未重跑、未合并**；`PHASE2A_V3_STOP` 维持有效。

---

## 0. 对 lcr 审查的接受

- **接受**：v3 N2 点估计比较受 FP32 非确定干扰；REJECT 当前 v4（control-only bootstrap）。
- **接受**：`U > δ` 不是自动 STOP，而是 INCONCLUSIVE；max 类指标不能用普通 bootstrap。
- **接受**：现有数据不足以证明"纯噪声"，也不足以证明"系统性劣化"——两者都未证实。
- **维持**：`PHASE2A_V3_STOP`；不批准 27 层集成；不追溯改写 v3 判定。

本文件按 lcr 要求的五项补充工作逐一交付。

---

## 1. 数据结构核查（lcr 建议 1）

### 1.1 「B1 graph per-trial max 496 vs 过滤 max 157」的解释

两者来自**不同过滤集合**，不是矛盾：

| 字段 | 含义 | B1 graph 值 |
|---|---|---|
| `per_trial[].graph_max_ulp` | 每 trial 的**原始** max ULP（含近零元素） | trial 3 = 496 |
| `graph_ulp.max_ulp` | 原始 max 的跨 run 最大值 | 496 |
| `graph_ulp.max_ulp_absref_ge_1e-3` | **|ref|≥1e-3 过滤后**的 max ULP | **157** |
| `graph_ulp.max_ulp_reference_abs` | 原始 max 所在元素的 |ref| | **9.17e-5**（近零） |

即：496 由 **|ref|≈9e-5 的近零元素**主导（ULP 距离在 |x|→0 无界），157 是排除近零后的过滤 max。这正是 v2/v3 引入的"近零过滤"设计，二者关系自洽。

### 1.2 v3 原始数据能否重建五项 N2 指标？

- **能**重建五项**聚合值**（`control_ulp`/`graph_ulp` 已存 max/p99/fraction/rel/nearzero 聚合）。
- **不能**重建五项指标的 **per-run 分布**：v3 只存了 `per_trial` 的**原始 max**（且只有 max，没有 p99/fraction/rel/nearzero 的 per-run 值）。
- 结论：**v3 数据不足以做 v4-R1 的 bootstrap/非劣效检验**，必须按新协议重新采集（含 per-run 五项指标落盘）。

### 1.3 采样单位独立性

- v3 结构：8 trials × 16 runs。**同一 trial 内 16 个 run 共享同一输入（static_in 固定）+ 同一 GPU 状态**，不独立。
- 只有 **trial** 是独立采样单位（每个 trial 换一个随机输入）。有效独立样本 n=8，不是 128。
- 印证 lcr："不能把 32×32 视为 1024 个独立样本"。v4-R1 必须**以 trial 为顶层重采样单位**。

---

## 2. 数值路径核查（lcr 建议 2）

### 2.1 已证实（代码级，VERIFIED）

- MLP = `fc_in → GELU → fc_out → dropout`（dropout p=0.0 eval 恒等，`modeling_progen.py:236-241`）。
- `FusedNewGELU` = gelu_new（`tanh`、`enable_fp_fusion=False`）、连续 FP32 CUDA、`empty_like` 新输出。
- graph capture 的就是 `mlp(static_in)` 这条链，与 eager 同一 `ProGenMLP.forward`。
- `fc_in`/`fc_out` = `nn.Linear`（addmm+偏置），FP32，shape `[6144,1536]`/`[1536,6144]`。

### 2.2 仅推测、需 DCU 实证（INFERRED，未证实）

| 项 | 状态 |
|---|---|
| eager vs graph 的 rocBLAS **solution ID / 归约路径 / GEMM 配置**是否一致 | 未证实（需 `ROCBLAS_LAYER=4` 或 rocblas-bench dump） |
| 张量 shape/stride/alignment/地址稳定性是否一致 | 部分（shape/ptr 已记录），stride/alignment 未记录 |
| workspace 状态、capture 前后分配差异 | capture 显存已记录（B1 +7168B、B8 +49152B），workspace 内容未核查 |
| replay 数据生命周期（输入拷贝完整性、输出覆盖、跨 replay 状态） | 生命周期 L1–L6 已过（哨兵/指针/交替/cross-shape），但 GEMM 级状态未查 |

**结论**：代码级路径等价已证实；GEMM solution/workspace 级等价**仍需 DCU 实证**，不能据此断言误差同分布。

---

## 3. N2 v4-R1 协议设计（非劣效，lcr 建议 3）

### 3.1 统计目标

回答：**「Graph 相对 Control 的额外数值误差，是否在预注册容忍界限 δ 内得到足够可信的证明？」**

对每个**预冻结统计量** `S_j ∈ {过滤 max ULP, 过滤 p99 ULP, fraction>1ULP, 过滤 max 相对误差, 近零 max 绝对误差}`：

```
Δ_j = S_j(Graph) − S_j(Control)
对 Δ_j 构建单侧置信区间 [L_j, U_j]
通过条件：U_j ≤ δ_j      （δ_j 预先冻结，非反推）
```

与 REJECT 方案的关键差别：① 两条路径都参与不确定性估计；② 验收的是**差异的置信上界**，不是 graph 点估计 vs control 上界。

### 3.2 五项统计量分别处理（不复用统一 per-run 模板）

| 统计量 | 采集/处理 |
|---|---|
| 过滤 max ULP | 保留原始极值 + 出现位置 + 超阈值事件；**极值单独用安全规则**，不 bootstrap max（NIST 提示 bootstrap 不适合极端值） |
| 过滤 p99 ULP | 保留**逐元素误差**，每次重采样内**重新计算 p99** |
| fraction>1ULP | 保留分子/分母 + 分层（按输入/trial），按采样簇重算比例 |
| 过滤 max 相对误差 | 保留原始最大值 + 位置，独立极值安全规则 |
| 近零 max 绝对误差 | 保留逐元素误差 + 近零过滤口径，独立绝对误差安全规则 |

### 3.3 配对 / 分层 / 层级采样

- **顶层采样单位 = trial**（固定输入+执行批次）；Control/Graph 在**同一实验块内交错**，配对比较。
- 按 trial 重采样（保留 trial/run/输入依赖结构），重算双方 S_j 与 Δ_j，得 Δ_j 的单侧置信上界。
- **不把 run 当 iid**；32×32 不视为 1024 个独立样本。

### 3.4 决策状态机（修正 N2 内部）

| 统计证据 | N2 结果 |
|---|---|
| 所有预注册指标 `U_j ≤ δ_j` 且所有硬性门槛通过 | **PASS** |
| 有充分证据证明劣化界限被突破（`L_j > δ_j`），或违反独立硬性上限 | **STOP** |
| `U_j > δ_j` 但 `L_j ≤ δ_j`（CI 跨 δ） | **INCONCLUSIVE**（证据不足，**不自动 STOP**） |
| 原始样本缺失 / 采样单位无效 / 环境不一致 | **INCONCLUSIVE / 协议无效** |

> 特别说明：`U > δ` 只代表"当前数据不能证明非劣效"，不是"确认劣化"；硬性上限被违反才直接 STOP。
> 这使 N2 与 P5 同属"统计证据不足→INCONCLUSIVE"一类，是状态机语义的**共同修订**（不宣称 P5 无变化）。

### 3.5 α / B / 样本量 / δ 的待定参数

| 参数 | lcr 建议（采纳为起点） |
|---|---|
| 置信水平 | 五项同时验收，Bonferroni 控制；每项**单侧 α=0.01**（合计 ≤0.05）；B1/B8 同声明时再按检验族修正 |
| Bootstrap B | 10000，并检查不同固定 seed 下端点稳定性 |
| trials | 32 作为探索预算，**不预设功效充分** |
| runs | 32 初始，需明确其独立性（实际采样单位是 trial） |
| δ_j | **必须由数值容忍要求与实际影响预先确定**，不按 v3 失败幅度反推 |

---

## 4. 离线模拟与功效分析（lcr 建议 4）

脚本：`n2_v4r1_simulation.py`（同目录，纯 stdlib，重尾对数正态模拟"过滤 max ULP/trial"，配对）。

结果（trials=32, reps=300, δ=0.05×control 量级）：

| 场景 | v3 PASS/STOP | v4-R1 PASS/STOP/INCONC |
|---|---|---|
| S1 完全同分布 (deg=0) | 154/**146** | 21/29/**250** |
| S2 小幅劣化 (deg=0.02) | 144/156 | 19/32/249 |
| S3 明显劣化 (deg=0.30) | 109/**191** | 2/**103**/195 |
| S4 稀有极值 (deg=0 重尾) | 147/153 | 25/19/256 |
| S6 缺失数据 | — | **INCONCLUSIVE** |

**功效结论（诚实）**：

1. **v3 的 max≤max 在 H0 下假 STOP ≈49%**——对 max 类统计量，比较两个 iid 极大值天然是抛硬币。这定量证实 lcr"点估计比较不可用"的判断。
2. **v4-R1 在重尾 + 32 trials 下大多 INCONCLUSIVE（~83%）**——它诚实（不假 PASS），但**功效不足**：32 个 trial 不足以在重尾噪声上证明非劣效或劣化。
3. **含义**：统计路线要么大幅加样本（成本高），要么先做**方差缩减**（配对 + trial 内聚合）。**更优路径是 lcr 指出的 `fc_out` 确定性化**——若低代价消除非确定，N2 退化为逐位一致，无需统计检验。

> 说明：本模拟是**示意性**（单统计量、简化分布、δ 未标定），用于定性比较方法行为，**不替代**真实数据上的预注册功效分析。

---

## 5. 新实验预注册（lcr 建议 5）

在获批后才冻结并采集新数据，预注册内容：

1. 冻结 N2 v4-R1 源码、δ_j、α/B/trials/runs、重采样层级、三态决策；
2. 冻结停止规则（任一硬性上限违反即 STOP；CI 跨 δ 记 INCONCLUSIVE）；
3. 冻结失败样本保留规则（不删、不重跑选优、多轮全记录）；
4. 冻结环境身份（HEAD、脚本 SHA256、torch/HIP/设备、权重 sha256）；
5. 只读/隔离测试先行，不改 Graph 执行路径、不跑完整 Benchmark、不合并 integration。

---

## 6. 结论与下一步

- **同意** lcr 最终意见：批准「重新设计 N2」研究任务；**不批准**「按旧 v4 公式重跑验收」。
- **建议优先**：在 N2 修订获批前，先单独开展 **`fc_out` 确定性化调查**（若低代价消除非确定，比持续修补 N2 门槛更有价值）。
- **保留**：独立固定输入、重复生成、**逐 Token 一致率**验证，不因 MLP 局部误差的统计处理方式而取消。
- 待 lcr 对 δ_j、α、样本量、是否启动 `fc_out` 确定性化给出口径后，再进入实现与预注册采集。

**当前冻结结论：`PHASE2A_V3_STOP` 有效，不批准 27 层集成。**
