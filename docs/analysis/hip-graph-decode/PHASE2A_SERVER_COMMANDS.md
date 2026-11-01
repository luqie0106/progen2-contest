# Phase 2A 修订候选 —— 服务器独立复测命令包（单行逐条粘贴）

> **定位（前置结论，不可忽略）**：Phase 2A v3 的真实 DCU 复测已经执行，**最终判定 = `PHASE2A_V3_STOP`**，
> 唯一失败项是 N2 数值等价包络（**当前诊断解释**为 `fc_out` 非确定 GEMM，尚未独立排除其他误差来源；详见 `PHASE2A_DCU_ACCEPTANCE.md`）。
> 本命令包用于对**修订候选**做新一轮独立复测，**不是**把 v3 当作"尚未测试"再宣布一次。
>
> - 若候选包含**新的 N2 统计门槛**（如 v4-R1 非劣效检验），必须**单独标注版本（v4）**，不能用新门槛追认旧 v3 PASS，
>   且 `tools/validate_phase2a_v3.py` 需相应升级，否则独立复算无效。
> - 即使全部门槛通过，也只代表**单层 MLP** 的 HIP Graph 候选可晋级**交错原型**验证（`PROCEED_TO_INTERLEAVED_PROTOTYPE`），
>   **不是**直接批准完整 27 层集成或 Phase 2B，也不代表完整 ProGen2 推理已获端到端收益；
>   当前计时反映连续调用吞吐，不能直接外推真实 generate 的端到端延迟。

## 0. 约定

- 每条命令**单行粘贴**，不要带 `root@...` 提示符；卡在 `>` 续行按 `Ctrl+C`。
- 主工作区在队友分支，**绝不 `git switch`**；只在独立 worktree 里跑。
- 输出目录用 **`mktemp -d`** 生成（排他、不会时间戳碰撞复用），**一次运行全程固定**该目录，严禁用 `ls -dt | head -1` 自动挑目录。
- Python 与 `tee` 的退出码分开记录：管道结束后**立即** `PIPE_RC=("${PIPESTATUS[@]}")` 原子捕获（中间不得插任何命令），再读 `${PIPE_RC[0]}`（Python）与 `${PIPE_RC[1]}`（tee）；`$?` 会取到 `tee` 的。
- 每条命令把**输出原样贴回**（含退出码行）。

---

## 1. 运行身份与预检（Phase A1 服务器侧）

先确认"本次要复测的候选 commit"。当前 v3 候选的参考身份如下（修订候选若变化，须由审计方先批准其 commit 与脚本 SHA256）：

- 候选 commit：`406a4a020e14920d1075d5291cb3f8335f89c943`（`result.json.git_commit` 已核实）
- P5 三态修复 commit（其父）：`2fdf58cdfc2d919210e7761a4d9749c48b4ae8c1`
- 修复后脚本 SHA256：`694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B`
- N2 判定规则：**v3 规则未变**（点估计 max≤max 包络）。若改为统计门槛则须标 v4。

```bash
cd /public/home/xdzs2026_b0651/progen2-contest && git worktree list
```

```bash
git -C /public/home/xdzs2026_b0651/progen2-contest rev-parse --abbrev-ref HEAD
```

```bash
git -C /public/home/xdzs2026_b0651/progen2-contest status --short --branch | head -40
```

```bash
ls -ld /root/hipgraph-phase2a 2>&1; git -C /root/hipgraph-phase2a rev-parse HEAD 2>&1
```

```bash
git -C /root/hipgraph-phase2a status --short --branch 2>&1 | head -40
```

**工作区清洁 gate（强制退出）**：`checkout --detach` 前必须执行下面这条——不干净就 `exit 1`，不得继续：

```bash
[ -z "$(git -C /root/hipgraph-phase2a status --porcelain)" ] && echo "WORKTREE_CLEAN" || { echo "WORKTREE_DIRTY: 存在未提交改动，禁止 checkout --detach（先清理或新建干净 worktree）"; exit 1; }
```

预期输出 `WORKTREE_CLEAN` 才继续；若输出 `WORKTREE_DIRTY` 且退出码 1，**停下贴回，禁止 checkout**。

```bash
git -C /root/hipgraph-phase2a fetch origin feat/hip-graph-decode && git -C /root/hipgraph-phase2a checkout --detach 406a4a020e14920d1075d5291cb3f8335f89c943 && git -C /root/hipgraph-phase2a rev-parse HEAD
```

（若 `origin` fetch 不通，把 `origin` 换成服务器上可用的 remote，例如 `github-xiandao`。若复测的是其它修订候选，把上面 commit 换成已批准的候选 commit。）

```bash
git -C /root/hipgraph-phase2a merge-base HEAD origin/integration/fp32-optimized
```

```bash
git -C /root/hipgraph-phase2a log -1 --format='%H %s'
```

```bash
sha256sum /root/hipgraph-phase2a/tools/phase2a_mlp_graph_bench.py /root/hipgraph-phase2a/docs/analysis/hip-graph-decode/PHASE2A_V3.md /root/hipgraph-phase2a/docs/analysis/hip-graph-decode/PHASE2A_RESULTS.md
```

（脚本 SHA256 必须等于审计方给定的该候选期望值；v3 候选为 `694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B`。对不上先停。）

```bash
python -c "import torch,sys; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), sys.version.split()[0])"
```

---

## 2. 回归自检（Phase D，纯 Python 不依赖 torch）

```bash
cd /root/hipgraph-phase2a && python tools/phase2a_mlp_graph_bench.py --check
```

```bash
echo "CHECK_EXIT=$?"
```

预期：23 行 `PASS <name>`，末尾 `{"status": "passed", "failed": []}`，`CHECK_EXIT=0`。**若有任何 FAIL，停下贴回。**

---

## 3. 正式 DCU 复测（Phase E，单条自包含命令：建目录→跑→退出码→哈希→证据块）

下面**一条命令**在同一 shell 里完成全部关键步骤（避免跨行/跨粘贴变量丢失），直接整行复制粘贴：

```bash
set -o pipefail; OUT=$(mktemp -d /root/hip-graph-phase2a-audit-XXXXXX); echo "OUT_DIR=$OUT"; cd /root/hipgraph-phase2a && python -u tools/phase2a_mlp_graph_bench.py --model-dir /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium --output-root "$OUT" --batches 1,8 2>&1 | tee "$OUT/run.log"; PIPE_RC=("${PIPESTATUS[@]}"); printf 'RUN_EXIT=%s TEE_EXIT=%s OUT_DIR=%s\n' "${PIPE_RC[0]}" "${PIPE_RC[1]}" "$OUT" | tee -a "$OUT/run.log"; sha256sum "$OUT/result.json" "$OUT/run.log"; echo "----EVIDENCE----"; sed -n '/BEGIN_PHASE2A_EVIDENCE/,/END_PHASE2A_EVIDENCE/p' "$OUT/run.log"
```

预期：`RUN_EXIT=0`；`OUT_DIR=/root/hip-graph-phase2a-audit-XXXXXX`；随后两行 sha256；再 `----EVIDENCE----` 后是证据块 JSON。
**若 `RUN_EXIT` 非 0，把 `run.log` 尾部 60 行也贴回。**

> - `PIPE_RC=("${PIPESTATUS[@]}")` 必须在管道结束后**立即**执行（中间不能插任何命令，含 `echo`），否则 PIPESTATUS 会被覆盖。
> - `${PIPE_RC[0]}` = Python 退出码、`${PIPE_RC[1]}` = tee 退出码。写 `RUN_EXIT=$?` 会取到 `tee` 的退出码，把 Python 崩溃误判为成功。
> - **不要加 `set -e`**：加了会在 Python 失败时于采集退出码之前就退出 shell。本命令只用 `set -o pipefail`，管道失败不会中断后续采集。
> - `RUN_EXIT`/`TEE_EXIT`/`OUT_DIR` 已用 `tee -a` **追加落盘**进 `run.log`（可被 `grep RUN_EXIT` 检索）；旧命令只 `echo` 到终端、没进 `run.log`，正是上次 `run.log` 无退出码行的原因。

---

## 4. 收尾取证与证据归档（固定 OUT_DIR，不自动挑目录）

**全程复用 §3 打印出来的同一个 `OUT_DIR`**（严禁 `ls -dt | head -1`，多人同跑会误读别人的目录）。先把 `OUT` 固定为 §3 打印的值：

```bash
OUT=/root/hip-graph-phase2a-audit-XXXXXX   # ← 替换为 §3 打印的 OUT_DIR
```

```bash
git -C /root/hipgraph-phase2a status --short --branch | tee "$OUT/git_status.txt"
```

```bash
git -C /root/hipgraph-phase2a rev-parse HEAD | tee "$OUT/git_head.txt"
```

```bash
git -C /root/hipgraph-phase2a merge-base HEAD origin/integration/fp32-optimized | tee "$OUT/git_merge_base.txt"
```

```bash
git -C /root/hipgraph-phase2a log -1 --format='%H %s' | tee "$OUT/git_log_1.txt"
```

```bash
sha256sum /root/hipgraph-phase2a/tools/phase2a_mlp_graph_bench.py | tee "$OUT/script_sha256.txt"
```

```bash
python -c "import torch,sys; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), sys.version.split()[0])" | tee "$OUT/env.txt"
```

```bash
cd /root/hipgraph-phase2a && python tools/validate_phase2a_v3.py "$OUT/result.json" --verbose 2>&1 | tee "$OUT/validator.log"; PIPE_RC=("${PIPESTATUS[@]}"); printf 'VALIDATE_EXIT=%s TEE_EXIT=%s\n' "${PIPE_RC[0]}" "${PIPE_RC[1]}" | tee -a "$OUT/validator.log"
```

```bash
echo "----RESULT_JSON----"; cat "$OUT/result.json"
```

> **贴回清单（缺一不可）**：
> 1. §1 全部命令输出（worktree list、HEAD、merge-base、sha256、设备名、worktree 干净状态）。
> 2. §2 的 `--check` 全量输出 + `CHECK_EXIT`（须为 0）。
> 3. §3 的 `OUT_DIR`、`RUN_EXIT`（须为 0）、`TEE_EXIT`（须为 0）、两行 sha256、证据块。
> 4. §4 的 `git_status.txt` / `git_head.txt` / `git_merge_base.txt` / `git_log_1.txt` / `script_sha256.txt` / `env.txt` / `validator.log` + `VALIDATE_EXIT`（`TEE_EXIT` 须为 0）。
> 5. **§4 的 `result.json` 完整内容**（独立复算需要 `timing` 原始轮次，证据块里没有，必须贴全量 JSON）。

---

## 5. 最终验收规则（审计员执行，不自动判定；四态 + 优先级）

按**优先级从高到低**判定，一旦命中即停，避免"证据不完整"掩盖"已观察到的失败"：

| 优先级 | 条件 | 独立审计结论 |
|---|---|---|
| 1（最高） | 身份不一致 / 关键证据缺失 / 无法独立复算 | `UNVERIFIED` |
| 2 | 证据有效，且至少一个正式门槛失败（含 N2） | `STOP` |
| 3 | 已验证门槛全部通过，但 P5 严格证据不足（仅靠 fallback） | `INCONCLUSIVE` |
| 4（最低） | 所有正式门槛 + P5 strict 证据完整通过 | `PROCEED_TO_INTERLEAVED_PROTOTYPE` |

> - **分别记录三栏**：`run_status`（运行是否完整/干净）、`gate_results`（逐 gate 原始结果）、`final_decision`（按上述优先级得出）。
>   即使 `final_decision=UNVERIFIED`，也要如实保留 `gate_results` 里已观察到的失败项，不得抹掉。
> - 不能只依据脚本自报 PASS 判定；必须以 `tools/validate_phase2a_v3.py` 的独立复算为准（`VALIDATE_EXIT=0` 且输出 `VALIDATOR_MATCH`）。
> - 独立复算器只覆盖**已存在的 v3 门槛**；若候选引入新 N2 统计门槛（如 v4-R1），必须单独标版本并升级复算器，否则判定无效。
> - v3 的 STOP（N2 失败）在 v3 规则下成立，任何修订候选复测不取消该结论。

**晋级标签口径（统一为 `PROCEED_TO_INTERLEAVED_PROTOTYPE`）**：

- 脚本/复算器自报的 `PROCEED_TO_27_LAYER` 是**任务书原标签**（含义＝"单层 MLP 候选通过、可晋级集成验证"），不作最终结论使用。
- 审计最终判定**统一映射为 `PROCEED_TO_INTERLEAVED_PROTOTYPE`**，二者不得混用。
- `PROCEED_TO_INTERLEAVED_PROTOTYPE` 指：把通过的单层 Graph 候选接入真实推理路径的**交错原型**（先验证端到端收益），
  **不是**直接批准完整 27 层集成，也**不进入 Phase 2B**；其层数、范围、是否允许 Graph capture 在进入该阶段前由审计方/任务书另行冻结，Phase 2A 不代定义。
