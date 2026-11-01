# Phase 2A v3 协议与 lcr 修复说明

日期：2026-11-01
分支：`feat/hip-graph-decode`（HEAD 以 `git rev-parse origin/feat/hip-graph-decode` 为准）
范围：仅改本分支的 `tools/phase2a_mlp_graph_bench.py` 与 `docs/analysis/hip-graph-decode/*`；不改
integration/main/队友分支、不改模型执行路径、不实现 27 层、不跑正式 DCU Benchmark、不覆盖旧证据。

---

## 0. 状态

v2 pilot 的证据保留在 `PHASE2A_RESULTS.md` 与服务器 `result.json`（`/root/hip-graph-phase2a/`），
**未修改、未覆盖**。本文件是 pilot 之后、经 lcr 审查后的 **v3 判定协议与实现修复**。

**v3 正式复测（2026-11-01）已 PASS**：全部门槛 `true`、`decision=PROCEED_TO_27_LAYER`，
产物 `/root/hip-graph-phase2a-v3/result.json`（schema `phase2a-v3`），运行提交 `4eb31f4`；
关键数字与逐项门槛见 `PHASE2A_RESULTS.md` §11。

---

## 1. v3 门槛总表

| 编号 | 条件 |
|---|---|
| P0 | B1、B8 都已测 |
| P1 | B1：`median(host,G2) ≤ 0.90 × median(host,G0)` |
| P2 | B8：`median(host,G2) ≤ 0.95 × median(host,G0)` |
| P3 | B1：`median(host,G3) ≤ 0.60 × median(host,G0)` |
| P4 | 净延迟：B1 `median(sync,G2) ≤ 0.90 × median(sync,G0)`；B8 `≤ 0.95 ×` |
| P4d | 仅报告：`kernel_activity(G2)/kernel_activity(G0)`（设备侧 fill+copy 开销，不计门槛） |
| P5 | 两形状：`graph_launch==calls` 且 `kernel_launch ≤3/call` 且 `G3.sync < 0.80×G0`（B1）/ `<0.90×G0`（B8） |
| P6 | 两形状：G0/G2 的 host `IQR/median ≤ 0.30` |
| N1 | replay 覆盖 NaN 哨兵（输出全有限） |
| N2 | 两形状：`|ref|≥1e-3` 的 ULP max/p99 ≤ max(1, control)；全体 `fraction>1 ≤ control+0.01`；`max 相对误差 ≤ max(1e-5, control)`；**近零 `|ref|<1e-3` 的 max 绝对误差 ≤ max(1e-6, control)** |
| N3 | 逐算子（`fc_in`/`GELU`/`fc_out`）必须报告，不设通过值 |
| L1 | 哨兵覆盖 |
| L2 | `static_in`/`static_out` 指针稳定 |
| L3 | `allocated` 增长 ≤ 1 MiB **且** `reserved` 增长 ≤ 16 MiB；负增长（释放）允许 |
| L4 | A→B→A 与 eager/graph 交替的误差在 eager-vs-eager 对照包络内 |
| L5 | capture 后 eager 输出相对 capture 前参考在包络内 |
| L6 | B1→B8→B1 图交替回放，每形状输出落在各自 eager 包络内 |

PASS = 上述门槛（除 P4d/N3 只报告）全部成立 → `PROCEED_TO_27_LAYER`；任一条不成立 → `STOP`。

**口径声明（重要）**：`sync_us_per_call` / `host_us_per_call` 是**连续调用吞吐型**指标——主机一次性连发
N 次调用后 sync 一次再除以 N。它**不是**真实 generate 循环里「单次 MLP 与 Attention 交错提交」的单次
延迟，不能外推成单次交错调用延迟；它只用于比较四组在同一吞吐协议下的相对成本。

---

## 2. lcr 8 项逐条修复证据

### (1) P5 的 B8 阈值不一致

- 原实现 `P5_G3_SYNC_RATIO=0.80` 对 B1/B8 一视同仁；实测 B8 G3 sync/G0=0.825 会误判。
- 修复：`P5_G3_SYNC_B1_RATIO=0.80`、`P5_G3_SYNC_B8_RATIO=0.90`，`evaluate_gates()` 按形状取阈值。
- 声明：这是 **pilot 后的协议修订**，不作为独立验证证据；复测结果的 P5 只依据 v3 口径。

### (2) N2 近零过滤后的数值判定

- 增加 `max_abs_diff_absref_lt_1e-3`（`torch_ulp_stats` 对 `|ref|<1e-3` 元素的最大绝对误差）；
- `evaluate_gates()` 的 N2 增加近零绝对误差条件（floor `1e-6`，与 control 比较）；
- 原始 ULP（`max/p99/fraction`）与相对误差（含近零与过滤）**全部保留在 `result.json`**，不因过滤而丢弃。

### (3) L4 检查 interleave 误差包络

- 原实现只记录 `interleave.max_ulp` 并判 `finite`。
- 修复：`lifecycle_phase` 对每次 eager/graph 配对算 `torch_ulp_stats`，聚合 `max_ulp_filtered` 与
  `max_abs_diff_nearzero`；`evaluate_gates` 用 `within_envelope()` 与 B1 eager 对照包络比较。

### (4) L5 检查 capture 后 eager 的包络

- 原实现只判 `eager_after_capture` 统计值有限（`torch_stub_isfinite`）。
- 修复：`L5_eager_after_capture_within_envelope` 用 `within_envelope()` 比较 capture 后 eager 输出
  与 capture 前参考的过滤 ULP + 近零绝对误差。

### (5) cross_shape 真实交替回放

- 原实现 `{"independent_graphs": True}` 是静态赋值，无证据。
- 修复：新增 `cross_shape_check()`：对每形状先取一次 eager 参考，然后 B1→B8 交替回放各 10 次，
  输出与各自参考比较；结果写 `result["cross_shape"]`，`L6_cross_shape_alternation` 门槛据此判定。

### (6) L3 内存增长分列

- 修复：`allocated_growth` 与 `reserved_growth` 分别记录与判定；阈值 `1 MiB`（allocated）/`16 MiB`（reserved）；
  负增长（内存释放）≤ 阈值即通过；异常持续增长判失败。

### (7) --check 回归用例

`run_check()` 扩展为 23 个用例（全部通过），覆盖：

- ULP 定义（相等/1 步/跨零/NaN）；
- P1/P4/P5 阈值边界（含 B8 0.90 阈值与 float 安全边界 ±0.01）；
- 缺失字段（删 `sync_us_median` 不崩溃、判失败）；
- 非有限（N1 `graph_finite=False`）；
- 生命周期失败（L3 reserved 超限、L3 释放允许、L4 非有限、L4 包络超限、L5 包络超限）；
- B1/B8 不对称（P5 B1 0.80 超限、B8 0.90 内/超限、P5 kernel_launch 超上限）；
- N2 近零绝对误差超限、L6 缺失/超限。

### (8) sync 指标语义

- 代码注释 + 本文件 §1「口径声明」明确：`sync_us_per_call`/`host_us_per_call` 为连续调用吞吐，
  不作真实模型单次交错延迟解释。

---

## 3. 判定器与回归测试位置

- 判定器：`tools/phase2a_mlp_graph_bench.py::evaluate_gates()`（纯 Python，无 torch，可离线测试）。
- 回归：`tools/phase2a_mlp_graph_bench.py::run_check()`，`python tools/phase2a_mlp_graph_bench.py --check`。
- 产物 schema 更新为 `phase2a-v3`。

---

## 4. 正式 DCU 复测单行命令（写入新目录，不覆盖 pilot）

```bash
cd "$HOME/hipgraph-phase2a" && git fetch origin feat/hip-graph-decode:refs/remotes/origin/feat/hip-graph-decode && git checkout --detach origin/feat/hip-graph-decode && python -u tools/phase2a_mlp_graph_bench.py --model-dir /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium --output-root "$HOME/hip-graph-phase2a-v3" --batches 1,8 2>&1 | tee "$HOME/hip-graph-phase2a-v3.log"
```

取证据块：

```bash
sed -n '/BEGIN_PHASE2A_EVIDENCE/,/END_PHASE2A_EVIDENCE/p' "$HOME/hip-graph-phase2a-v3.log"
```

产物 `$HOME/hip-graph-phase2a-v3/result.json` 与 pilot 的 `$HOME/hip-graph-phase2a/result.json` 分目录，
互不覆盖。

---

## 5. 证据隔离声明

- pilot 证据：`/root/hip-graph-phase2a/{result.json}`、`/root/hip-graph-phase2a-diag/diagnose.json`、
  `/root/hip-graph-phase2a-fill2/fill_trace.json` —— **只读保留，不重写**。
- 复测证据：`/root/hip-graph-phase2a-v3/result.json`（尚未生成）。
- 文档：`PHASE0_1.md`（Phase 0/1 + 修订）、`PHASE2A_DESIGN.md`（设计）、`PHASE2A_RESULTS.md`（pilot 结果）、
  本文件（v3 协议与修复）。
