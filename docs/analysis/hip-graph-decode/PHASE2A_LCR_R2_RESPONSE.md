# Phase 2A v3 —— lcr 第 2 轮审查整改回复（供 lcr 复审）

- 日期：2026-11-01
- 对象：`feat/hip-graph-decode`；修复提交 `8dc6c126123c45176eaefb3988309d38ae87a8e0`（`2 files changed, 94 insertions(+), 35 deletions(-)`）
- 范围：本轮**只改文档**（身份快照 + 服务器命令包）；**未改任何判定代码、未重跑 DCU、未动 N2 判定规则**。

## 0. 定位与前置结论（不变）

- Phase 2A v3 真实 DCU 复测已执行，**最终判定 = `PHASE2A_V3_STOP`**（唯一失败项 N2 数值等价包络；**当前诊断解释**为 `fc_out` 非确定 GEMM，尚未独立排除其他误差来源），见 `PHASE2A_DCU_ACCEPTANCE.md`。
- 命令包定位为**修订候选的独立复测**，不忽略原 v3 STOP，也不把 v3 重宣布为"尚未测试"。

## 1. 问题 1（复测代码身份不一致）—— 已修

lcr 指出：命令包要求 `2fdf58c`，而静态审计 A1 表仍写 `e927194` / 脚本 SHA256 `0EAE477F…`，与命令包要求的 `694F1613…` 矛盾。

- `PHASE2A_STATIC_AUDIT.md` A1 表已更新为**实际测试身份**：
  - DCU 复测实际 commit = `406a4a020e14920d1075d5291cb3f8335f89c943`（`result.json.git_commit` 已核实）
  - 实验脚本 SHA256 = `694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B`
  - 旧 `e927194` / `0EAE477F…` 降为"历史对照"
- **代码身份已确认**：`2fdf58c` = "Phase 2A v3: P5 graph-API-unobserved => INCONCLUSIVE, not weak PASS"——**只修 P5、不含 N2 改动**；`406a4a0` 是其直接后继（仅追加 P5 修复报告文档），两者脚本 SHA256 同为 `694F1613…`。
- **N2 判定规则未变**（仍为 v3 的「点估计 max≤max」包络），STOP 在 v3 规则下成立。若候选引入新 N2 统计门槛，须单独标 **v4**。
- 另补：命令包 §1 增加「worktree 有未提交改动时不得直接 `checkout --detach`」的 gate。

## 2. 问题 2（退出码 / 目录）—— 已修

- `PHASE2A_SERVER_COMMANDS.md` §3 改用 `mktemp -d /root/hip-graph-phase2a-audit-XXXXXX`（排他目录，避免时间戳碰撞复用）。
- 退出码改用 `${PIPESTATUS[0]}` 区分 **Python 进程失败** vs `tee` 写盘失败，并注明 `$?` 会取到 `tee` 的退出码。

## 3. 问题 3（证据归档）—— 已修

- 删除 `ls -dt | head -1` 自动挑目录；改为**固定 OUT_DIR**（§3 打印后全程复用，多人同跑不误读）。
- §4 在同一证据目录归档：`result.json` / `run.log` / git HEAD / 工作区状态 / merge-base / 脚本 SHA256 / Python-Torch-HIP-设备环境 / Python 退出码 / 独立复算器 `tools/validate_phase2a_v3.py` 的输出与退出码。
- 明确"不能只依据脚本自报 PASS 判定，必须以独立复算为准"。

## 4. 补充规则（P5 fallback / 四态判定）—— 已落实

命令包 §5 新增**四态最终验收规则**：

| 优先级 | 条件 | 独立审计结论 |
|---|---|---|
| 1（最高） | 身份不一致 / 关键证据缺失 / 无法独立复算 | `UNVERIFIED` |
| 2 | 证据有效，且至少一个正式门槛失败（含 N2） | `STOP` |
| 3 | 已验证门槛全部通过，但 P5 严格证据不足（仅靠 fallback） | `INCONCLUSIVE` |
| 4（最低） | 所有正式门槛 + P5 strict 证据完整通过 | `PROCEED_TO_INTERLEAVED_PROTOTYPE` |

（静态审计 `PHASE2A_STATIC_AUDIT.md` §6-问题3 已单列过 P5 fallback 与任务书"证据不足不得 PASS"的冲突，本次命令包以四态规则将其落地为判定口径。**第 2 轮后按 lcr 意见追加**：判定按优先级命中即停，并分别记录 `run_status`/`gate_results`/`final_decision`；晋级标签统一为 `PROCEED_TO_INTERLEAVED_PROTOTYPE`，脚本自报的 `PROCEED_TO_27_LAYER` 是任务书原标签、仅作"可晋级集成验证"信号，不直接批准 27 层/Phase 2B。详见命令包 §5 与 `PHASE2A_LCR_R3_RESPONSE.md`。）

## 5. 待 lcr 给口径（未实施、未重跑）

N2 v4-R1（非劣效）仍待 lcr 决定，落定前**不实施、不重跑**：

1. δ_j、α（是否 Bonferroni 单侧 99%）；
2. trials / runs 样本量；
3. max 类极值统计量的安全规则；
4. 是否优先启动 `fc_out` 确定性化调查（离线模拟建议的最优路径）。

当前冻结 `PHASE2A_V3_STOP`、不进 27 层；即便未来 PASS，也只建议 `PROCEED_TO_INTERLEAVED_PROTOTYPE`，不直接进 Phase 2B。

## 6. 本轮改动清单

- `docs/analysis/hip-graph-decode/PHASE2A_STATIC_AUDIT.md`：A1 身份快照 + §0/§8 同步。
- `docs/analysis/hip-graph-decode/PHASE2A_SERVER_COMMANDS.md`：命令包重写（mktemp / PIPESTATUS / 固定 OUT_DIR / 完整归档 / 四态 / 定位）。
