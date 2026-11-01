# Phase 2A v3 —— 真实 DCU 复测证据核实记录（SSH 实测）

- 日期：2026-11-01
- 方式：服务器 `worker-0` 只读复核（**不切分支、不重跑 DCU、不写仓库**）
- 复测产物：`/root/hip-graph-phase2a-v3-audit-20261101T185030Z/`（`result.json` + `run.log`）
- 结论来源：本文件所有数字均为**服务器实测输出**，非转述、非推断。

## 0. 一句话结论

`result.json` 完整可复算：脚本自报 `decision=STOP`，**独立复算器复算 `decision=STOP`，`decision_match=true`、`gate_mismatches=0`、`summary_diffs=0`**；身份三方一致；唯一失败门槛 `N2_ulp_within_eager_control_envelope`，P5 为 strict。

## 1. 身份闭环（实测）

| 项 | 实测值 | 依据 |
|---|---|---|
| 服务器 worktree HEAD | `406a4a020e14920d1075d5291cb3f8335f89c943` | `git rev-parse HEAD` |
| `result.json.git_commit` | `406a4a020e14920d1075d5291cb3f8335f89c943` | `python3` 抽取 |
| `result.json.git_branch` | `""`（detached） | `python3` 抽取 |
| 脚本对象哈希（`406a4a0`） | `694f161346c771bc9467c5f92c804d29490f6b103f294f849fd0dc53b1a5882b` | `git show 406a4a0:tools/phase2a_mlp_graph_bench.py \| sha256sum` |
| 验证器对象哈希（`1294a2a`） | `911025bc8c97c425341a5434daa0f4533919d9551c556b1caeeea5f0bd131bd3` | `git show 1294a2a:tools/validate_phase2a_v3.py \| sha256sum` |

与本机 `Get-FileHash` 一致（脚本 `694F1613…`、验证器 `911025BC…`）。**worktree HEAD == result.json.git_commit**，服务器/本机/文档三方身份一致。

## 2. 判定闭环（独立复算实测）

`validate_phase2a_v3.py`（锁定 `1294a2a` 版本）对真实 `result.json` 复算：

- `independent_decision = STOP`；`script_decision = STOP`；`decision_match = true`
- `gate_mismatches = {}`（16 个 gate 逐项一致）；`summary_numeric_diffs = []`（timing 重算无差异）
- 输出 `VALIDATOR_MATCH`；`VALIDATE_EXIT=0`

## 3. N2 失败真实数字（graph vs control，graph 超限）

| 形状 | 指标 | control | graph | 判定 |
|---|---|---|---|---|
| B1 | `p99_ulp_absref_ge_1e-3` | 11.7 | **13.4** | 超限 |
| B1 | `max_ulp` | 352.0 | **496.0** | 超限 |
| B1 | `p99_ulp_max` | 14.6 | **16.0** | 超限 |
| B1 | `max_relative_error` | 2.815e-5 | **4.593e-5** | 超限 |
| B8 | `max_ulp_absref_ge_1e-3` | 256.0 | **272.0** | 超限 |
| B8 | `max_relative_error_ge_1e-3` | 2.044e-5 | **3.099e-5** | 超限 |

`gate_failures.N2` 原文：`"graph ULP/relative/near-zero-absolute distribution exceeds the eager-vs-eager control envelope"`。

## 4. 性能 / P5 / per_op（实测）

- `graph_runtime_modes`：B1 **strict**、B8 **strict**（profiler 中 G2/G3 的 `graph_launch_api_count=20` == `profiled_calls=20`，`hipGraphLaunch` 20 次观测）。
- P4d（仅报告）`device_activity_ratio_G2_over_G0`：B1 **1.1312**、B8 **1.1636**。
- `per_op`：`fc_in`/`gelu` 逐位确定（`bitwise_deterministic=true`，`max_ulp=0`）；`fc_out` 非确定（B1 `max_ulp=112`、B8 `max_ulp=6144`，`bitwise_deterministic=false`）。此为「`fc_out` 非确定」的实测依据（**当前诊断解释**，尚未独立排除其他误差来源）。

## 5. 产物完整性与环境（实测）

| 项 | 实测值 |
|---|---|
| `result.json` SHA256 | `0bea5ff764167bc02eab23e50b110ba3e52dda76f1204850e8396e665a25ad2b` |
| `run.log` SHA256 | `a34a848ee2b0bd7b75ea2b276141ff253606105b1420584d906d9b8b493e90d6` |
| Torch / HIP / 设备 | 2.4.1 / 6.1.25065 / `BW` |
| 模型 | `n_embd=1536`、`n_inner=6144`、`gelu_new`、加载 1.67s |

## 6. 如实记录的缺口

- `run.log` 内**无显式 `RUN_EXIT=` 行**：本次复测是旧命令所跑，Python 退出码未写入 `run.log`。完整性改由「`result.json` 完整写出（含 `decision`/`gates`/`gate_failures`）+ 独立复算 `VALIDATE_EXIT=0` 且 `VALIDATOR_MATCH`」闭合。
- 本轮命令包（`PHASE2A_SERVER_COMMANDS.md` §3/§4）已修复：用 `PIPE_RC=("${PIPESTATUS[@]}")` 原子捕获并显式打印 `RUN_EXIT`/`TEE_EXIT`，避免再次出现该缺口。
