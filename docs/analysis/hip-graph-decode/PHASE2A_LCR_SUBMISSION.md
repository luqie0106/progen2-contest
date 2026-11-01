# Phase 2A v3 —— 第 2 轮 CONDITIONAL_ACCEPT 整改完成 + 真实证据提交（供 lcr 终审）

- 日期：2026-11-01
- 分支：`feat/hip-graph-decode`，HEAD `7ba67723939678247fc8c354bd08acde9cd1d875`

## 0. 本轮回应什么

lcr 第 2 轮结论 = `CONDITIONAL_ACCEPT`，要求：三项整改（P1 退出码原子性 / P1 四态优先级 / P2 晋级口径统一）+ 复测前四项最后检查（实际 diff / shell 故障路径 / 身份闭环 / 证据闭环）。本轮**全部完成**，并用服务器 SSH 只读复核拿到**真实数据**（不切分支、不重跑 DCU、不写仓库）。

## 1. 提交清单（新→旧）

| 提交 | 内容 |
|---|---|
| `7ba6772` | 命令包：退出码 `tee -a` 落盘进 `run.log`（修复「旧 run.log 无 RUN_EXIT 行」） |
| `906869d` | 新增 `PHASE2A_EVIDENCE_VERIFIED.md`（SSH 实测证据链）；R3 检查 3/4 填入服务器实测值 |
| `315eed5` | R3 整改：退出码数组捕获、四态优先级、晋级标签统一、`fc_out` 措辞软化 |
| `32e6d7c` | R2 整改回复 |
| `8dc6c12` | R2 修复：A1 身份快照 + 命令包重写 |

## 2. 四项最后检查结果（全部服务器实测）

| 检查 | 结果 |
|---|---|
| 1 实际 diff | `8dc6c12` 只改两份文档，**执行源码 / validator / N2 门槛均未动** |
| 2 shell 故障路径 | 三路径实测：`PY=7/TEE=0`、`PY=0/TEE=1`、反例 `echo` 插中间丢退出码；无 `set -e` |
| 3 身份闭环 | `result.json.git_commit` = 服务器 worktree HEAD = `406a4a0…`；脚本 `694f1613…`、验证器 `911025bc…`（服务器与本机一致） |
| 4 证据闭环 | 独立复算真实 `result.json`：`STOP=STOP`、`decision_match=true`、`gate_mismatches=0`、`summary_diffs=0`、`VALIDATOR_MATCH`、`VALIDATE_EXIT=0`；产物 sha256 `0bea5ff7…`/`a34a848e…` |

## 3. 核心结论（不变 + 已被真实数据坐实）

- `PHASE2A_V3_STOP` 有效、不撤销；`decision=STOP` 由**独立复算器**复算确认（非脚本自报）。
- 唯一失败门槛 `N2_ulp_within_eager_control_envelope`（B1 `p99 13.4>11.7`、`max 496>352`；B8 `max 272>256`、相对误差 `3.099e-5>2.044e-5`）。
- P5 为 strict（`graph_launch_api_count=20 == profiled_calls=20`）；P4d `device_activity_ratio_G2/G0` = 1.1312 / 1.1636。
- N2 根因（`per_op` 实测）：`fc_in`/`gelu` 逐位确定，**`fc_out` 非确定**（B1 `max_ulp=112`、B8 `max_ulp=6144`）；`per_trial` 配对数据 graph 不系统性更差（B1 3/8、B8 2/8 trial 才 graph>control）→ 印证「点估计 max≤max 是抛硬币」，非 graph 系统性劣化。

## 4. 请 lcr 审的文件（按顺序）

1. `PHASE2A_LCR_R3_RESPONSE.md` —— 整改回复 + 四项检查
2. `PHASE2A_EVIDENCE_VERIFIED.md` —— SSH 实测证据链（含 §6 如实记录的 run.log 退出码缺口）
3. `PHASE2A_SERVER_COMMANDS.md` —— 命令包全文（mktemp / PIPESTATUS 数组 / 固定 OUT_DIR / 完整归档 / 四态优先级 / 标签统一）
4. `PHASE2A_STATIC_AUDIT.md` —— A1 身份快照（`406a4a0` + `694F1613`）
5. `PHASE2A_LCR_R2_RESPONSE.md` —— R2 历史（已同步四态优先级 + 标签统一）

## 5. 待 lcr 决定（下一阶段，非本轮收口）

- N2 解决方向：**A `fc_out` 确定性化（首选）** vs **B N2 v4-R1 非劣效检验**（需定 δ_j / α / trials-runs / max 类极值安全规则）。
- 在此之前：不实施任何 N2 v4/v4-R1、不重跑、不进 27 层；v3 STOP 与 v4 提案严格分离。
