# ProGen2 HIP Graph Phase 2A v3 —— P5 修复 + 真实 DCU 验收状态

- 审计员：本会话（DeepSeek 编码代理）
- 日期：2026-11-01
- 分支：`feat/hip-graph-decode`（提交链：`e927194` → `9f99d76`（审计报告）→ **`2fdf58c`（P5 修复）**）

---

## 1. 执行摘要

| 项 | 结论 |
|---|---|
| P5 修复 | **已完成并独立提交**（`2fdf58c`），weak fallback 已移除，改三态判定。 |
| 回归测试 | **28/28 PASS**（原 23 + 新增 5 项反例）。 |
| 真实 DCU 运行 | **BLOCKED** —— 本机无 DCU、无到服务器 `xdzs2026_b0651` 的 SSH 通道（已核实：`known_hosts` 仅含 `github.com`，无 `ssh config`）。 |
| 是否声称实验 PASS | **否**。未运行 DCU，无 `result.json`，未作任何 PASS/STOP 结论。 |

---

## 2. P5 修复（独立提交 `2fdf58c`）

### 2.1 修复前的问题

原 `evaluate_gates()` 对 P5 存在 `weak_runtime_api_unobserved` fallback：

```python
fallback = (graph_apis == 0 and kernel_apis <= 3*calls and device_activity>=3*calls and replay_cheap)
runtime_ok = runtime_ok and (strict or fallback)   # fallback 也算 PASS
```

即 **`hipGraphLaunch` 未观测到（graph_apis==0）时仍可能判 PASS**，违反验收协议"关键 Graph API 可观测才允许 PASS"。

### 2.2 修复后（三态判定）

| 情形 | 判定 |
|---|---|
| `graph_apis == calls` 且 `kernel_launch ≤ 3×calls` 且 `replay_cheap` | `strict` → P5 PASS |
| `graph_apis == 0`（`hipGraphLaunch` 不可观测） | `inconclusive_api_unobserved` → **INCONCLUSIVE** |
| API 计数不匹配（`0 < graph_apis != calls`）/ kernel 超限 / replay 不更便宜 / profiler 缺失 | `bad` → **FAIL（STOP）** |

最终 `decision` 三态：
- 全部 gate 通过且无 inconclusive → `PROCEED_TO_27_LAYER`；
- 仅 P5 因 API 不可观测而 inconclusive、其余 gate 全过 → **`INCONCLUSIVE`**；
- 否则 → `STOP`。

### 2.3 NaN / None / 零分母核查（返回失败 vs 抛异常）

| 情形 | 行为 |
|---|---|
| `host/sync` 为 `None` | `less_equal` 返回 `False` → gate FAIL（不抛异常） |
| `host/sync` 为 `NaN` | `a <= b` 为 `False` → gate FAIL（不抛异常） |
| P6 median 为 0 | 被 `not median` 守卫跳过 → FAIL（**不抛 ZeroDivisionError**） |
| P6 median 为 NaN | `(p75-p25)/NaN = NaN`，`NaN<=0.30` 为 `False` → FAIL（不抛异常） |
| P4d 分母为 0 | `if (dev_g0 and ...)` 守卫 → 报告 None（不抛异常） |

### 2.4 新增 5 项回归测试（`run_check` 23 → 28）

| 测试 | 反例 |
|---|---|
| `P5_graph_api_unobserved_inconclusive` | graph_launch==0 → INCONCLUSIVE（非 PASS） |
| `P5_graph_api_count_mismatch_fail` | graph_launch=5≠calls → FAIL |
| `P5_missing_profiler_inconclusive` | profiled_calls 缺失 → INCONCLUSIVE |
| `NaN_host_time_fail` | host 中位数 NaN → FAIL |
| `zero_median_p6_fail` | median=0 → FAIL（无 ZeroDivisionError） |

### 2.5 提交与哈希

| 项 | 值 |
|---|---|
| 提交 | `2fdf58cdfc2d919210e7761a4d9749c48b4ae8c1` "Phase 2A v3: P5 graph-API-unobserved => INCONCLUSIVE, not weak PASS" |
| diff | `tools/phase2a_mlp_graph_bench.py`：+67 −11 |
| `--check` | 28/28 PASS，`{"status":"passed","failed":[]}`，退出码 0 |
| 修复后脚本 SHA256 | `694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B` |
| 独立复算器同步 | `VALIDATE_phase2a_v3.py` 已同步三态；交叉校验 `CROSS_CHECK: PASS`（含"API 不可观测→INCONCLUSIVE"负对照） |
| 推送 | `9f99d76..2fdf58c feat/hip-graph-decode -> feat/hip-graph-decode` |

---

## 3. 真实 DCU 运行：BLOCKED

- **已核实无 DCU/SSH**：`~/.ssh/known_hosts` 仅含 `github.com`（无 DCU 主机）；无 `~/.ssh/config`；本机无 DCU 设备。
- 因此**真实 DCU 复测无法由本代理执行**，也不能声称已运行。

### 3.1 可独立执行的服务器命令

见本地工作文件 `data/hip-graph-phase2a-audit/SERVER_COMMANDS.md`（未入 git；已更新为 fetch 修复提交 `2fdf58c`，并校验脚本 SHA256=`694F1613…`）。要点：

- §1 预检（worktree / HEAD / merge-base / sha256 / 设备）。
- §2 `--check`（应为 28/28）。
- §3 单条自包含复测命令（唯一目录 + pipefail + 退出码 + sha256 + 证据块）。
- §4 `cat result.json` 全量。

拿到 `result.json` 后，本代理用 `VALIDATE_phase2a_v3.py` 独立复算，输出 Gate|阈值|实际值|脚本判定|独立判定|原始证据，并给最终判定。

---

## 4. 最终决策

**BLOCKED**（真实测试尚未执行、且本代理无法获得必需环境）。

- 静态审计遗留问题（P5 weak fallback）已修复并独立提交；回归测试 28/28。
- 真实 DCU 复测是给出 `PHASE2A_V3_PASS / STOP / INCONCLUSIVE` 的唯一前提，尚未执行。
- 即使未来复测 PASS，也只建议进入 `PROCEED_TO_INTERLEAVED_PROTOTYPE`，**禁止直接进入 Phase 2B/27 层集成**。

**区分**：本轮产出全部为 `VERIFIED`（代码/测试/身份）；DCU 性能/数值/生命周期一律 `UNVERIFIED`；无任何历史 pilot 数据被当作本轮结论。
