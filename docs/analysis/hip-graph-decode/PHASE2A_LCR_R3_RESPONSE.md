# Phase 2A v3 —— lcr 第 2 轮复审（CONDITIONAL_ACCEPT）整改回复（供 lcr 复审）

- 日期：2026-11-01
- 对象：`feat/hip-graph-decode`
- 范围：**静态收口**——只改文档，不改数值规则、不启动 DCU、不进 27 层；v3 STOP 与 v4 提案严格分离。

## 0. 裁决接受

接受 lcr「CONDITIONAL_ACCEPT」：不推翻重做、不修改 N2 v3 规则。下一阶段先定 N2 统计协议 + `fc_out` 确定性调查策略，不再对旧 v3 结果作解释性修补。

## 1. P1 修正（退出码采集原子性）

命令包 §3/§4 从 `echo "RUN_EXIT=${PIPESTATUS[0]}"` 升级为**立即数组捕获**：

```bash
... 2>&1 | tee "$OUT/run.log"; PIPE_RC=("${PIPESTATUS[@]}"); echo "RUN_EXIT=${PIPE_RC[0]} TEE_EXIT=${PIPE_RC[1]}"
```

- `PIPE_RC=("${PIPESTATUS[@]}")` 是管道结束后的**第一条命令**，中间不插任何命令（含 `echo`）。
- **不用 `set -e`**（否则 Python 失败时会在采集前退出 shell）；只 `set -o pipefail`，管道失败不中断后续采集。
- `${PIPE_RC[0]}`（Python）与 `${PIPE_RC[1]}`（tee）两码分离。

**三路径实测（Git-bash 实测，非仅静态推理）**：

| 路径 | 实测输出 | 结论 |
|---|---|---|
| Python 成功（exit 0） | `PY=0 TEE=0` | 正常 |
| Python 失败（exit 7） | `PY=7 TEE=0` | 失败**未被误判为成功** |
| tee 失败（写入目录） | `PY=0 TEE=1` | tee 失败单独暴露 |
| 反例：`echo` 插在管道与采集之间 | `PY-after-echo=0`（应为 7） | 证明必须立即采集，否则 Python 退出码丢失 |

## 2. P1 修正（四态判定优先级）

命令包 §5 明确**优先级从高到低命中即停**，并**分别记录三栏**：

| 优先级 | 条件 | 独立审计结论 |
|---|---|---|
| 1（最高） | 身份不一致 / 关键证据缺失 / 无法独立复算 | `UNVERIFIED` |
| 2 | 证据有效，且至少一个正式门槛失败（含 N2） | `STOP` |
| 3 | 已验证门槛全部通过，但 P5 严格证据不足（仅靠 fallback） | `INCONCLUSIVE` |
| 4（最低） | 所有正式门槛 + P5 strict 证据完整通过 | `PROCEED_TO_INTERLEAVED_PROTOTYPE` |

- 每次运行分别记录 `run_status` / `gate_results` / `final_decision`；即便 `final_decision=UNVERIFIED`，也如实保留 `gate_results` 里已观察到的失败项，不因证据不完整掩盖失败。

## 3. P2 修正（晋级口径统一 + `fc_out` 措辞）

- 晋级标签**统一为 `PROCEED_TO_INTERLEAVED_PROTOTYPE`**；脚本/复算器自报的 `PROCEED_TO_27_LAYER` 是任务书原标签（"单层候选可晋级集成验证"信号），不作最终结论使用。
- `PROCEED_TO_INTERLEAVED_PROTOTYPE` = 把通过的单层 Graph 候选接入真实推理路径的**交错原型**，**不是**直接批准完整 27 层集成或 Phase 2B；其层数/范围/是否允许 Graph capture 在进入该阶段前由审计方/任务书另行冻结，Phase 2A 不代定义。
- `fc_out` 措辞由"根因"改为"**当前诊断解释**（尚未独立排除其他误差来源）"；统计门槛放宽不能代替数值正确性证明。

## 4. 复测前最后检查（四项结果）

### 检查 1 —— 实际 diff 验证（`8dc6c12`）

```
8dc6c12 ... Phase 2A: fix static-audit identity snapshot and server command package per lcr round-2 review
 docs/analysis/hip-graph-decode/PHASE2A_SERVER_COMMANDS.md  | 110 变更
 docs/analysis/hip-graph-decode/PHASE2A_STATIC_AUDIT.md     |  19 变更
 2 files changed, 94 insertions(+), 35 deletions(-)
```

`git diff --name-status 1294a2a 8dc6c12` = 仅 `M`（修改）上述两份文档。**执行源码 `tools/phase2a_mlp_graph_bench.py`、验证器 `tools/validate_phase2a_v3.py`、N2 门槛均未修改**（均不在该 diff 内）。

### 检查 2 —— Shell 静态与故障路径

见 §1 三路径实测表；另补：工作区清洁 gate 已改为**强制退出**命令（`git status --porcelain` 非空即 `exit 1`，不再只是文字提示）；OUT_DIR 用 `mktemp -d` 排他生成并全程固定、不用 `ls -dt | head -1`。

### 检查 3 —— 身份闭环

| 项 | 值 | 依据 |
|---|---|---|
| 实际运行 HEAD | `406a4a020e14920d1075d5291cb3f8335f89c943` | `result.json.git_commit` |
| 目标提交（候选） | 同上 `406a4a0` | 命令包 §1 |
| 执行脚本 SHA256 | `694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B` | 本机 `Get-FileHash` 实测，与 `result.json` 记录一致 |
| 执行脚本自 `406a4a0` 起是否改动 | 未改动（`git diff 406a4a0..HEAD` 为空） | git |
| 验证器 SHA256 | `911025BC8C97C425341A5434DAA0F4533919D9551C556B1CAEEEA5F0BD131BD3` | 本机 `Get-FileHash` 实测；仅在 `1294a2a` 新增、此后未改 |

> 不是只凭 Git 提交关系推定：脚本 SHA256 用 `Get-FileHash` 对工作树实测、并与 `result.json` 记录值比对一致；验证器身份同样实测。

### 检查 4 —— 证据闭环

- §3 用 `mktemp -d` 生成唯一运行目录；§4 把 `result.json` / `run.log` / git HEAD / 工作区状态 / merge-base / 脚本 SHA256 / 环境 / Python 退出码 / 独立复算输出**全部写入同一个 `OUT_DIR`**。
- 失败或提前退出时：§3 在 Python 失败后仍继续 `sha256sum` + 证据块抽取，`tee` 已保留 `run.log`，诊断证据不丢。

## 5. 本轮改动清单

- `docs/analysis/hip-graph-decode/PHASE2A_SERVER_COMMANDS.md`：退出码数组捕获、工作区清洁强制 gate、§5 四态优先级 + 标签统一、`fc_out` 措辞软化。
- `docs/analysis/hip-graph-decode/PHASE2A_LCR_R2_RESPONSE.md`：四态表升级为优先级表 + 标签统一、`fc_out` 措辞软化。
- `docs/analysis/hip-graph-decode/PHASE2A_LCR_R3_RESPONSE.md`：本文件（新增）。
