# Phase 2A 修订候选 —— 服务器独立复测命令包（单行逐条粘贴）

> **定位（前置结论，不可忽略）**：Phase 2A v3 的真实 DCU 复测已经执行，**最终判定 = `PHASE2A_V3_STOP`**，
> 唯一失败项是 N2 数值等价包络（根因 `fc_out` 非确定 GEMM），详见 `PHASE2A_DCU_ACCEPTANCE.md`。
> 本命令包用于对**修订候选**做新一轮独立复测，**不是**把 v3 当作"尚未测试"再宣布一次。
>
> - 若候选包含**新的 N2 统计门槛**（如 v4-R1 非劣效检验），必须**单独标注版本（v4）**，不能用新门槛追认旧 v3 PASS，
>   且 `tools/validate_phase2a_v3.py` 需相应升级，否则独立复算无效。
> - 即使全部门槛通过，也只代表**单层 MLP** 的 HIP Graph 候选可晋级 27 层完整模型验证，不代表完整 ProGen2 推理已获端到端收益；
>   当前计时反映连续调用吞吐，不能直接外推真实 generate 的端到端延迟。

## 0. 约定

- 每条命令**单行粘贴**，不要带 `root@...` 提示符；卡在 `>` 续行按 `Ctrl+C`。
- 主工作区在队友分支，**绝不 `git switch`**；只在独立 worktree 里跑。
- 输出目录用 **`mktemp -d`** 生成（排他、不会时间戳碰撞复用），**一次运行全程固定**该目录，严禁用 `ls -dt | head -1` 自动挑目录。
- Python 与 `tee` 的退出码分开记录：管道后用 `${PIPESTATUS[0]}` 取 Python 退出码（`$?` 会取到 `tee` 的）。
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

（**若 worktree 有未提交改动，不得直接 `checkout --detach`**：先 `git -C /root/hipgraph-phase2a status` 确认干净，或新建一个干净 worktree，再继续。）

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
set -o pipefail; OUT=$(mktemp -d /root/hip-graph-phase2a-audit-XXXXXX); echo "OUT_DIR=$OUT"; cd /root/hipgraph-phase2a && python -u tools/phase2a_mlp_graph_bench.py --model-dir /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium --output-root "$OUT" --batches 1,8 2>&1 | tee "$OUT/run.log"; echo "RUN_EXIT=${PIPESTATUS[0]}"; echo "OUT_DIR=$OUT"; sha256sum "$OUT/result.json" "$OUT/run.log"; echo "----EVIDENCE----"; sed -n '/BEGIN_PHASE2A_EVIDENCE/,/END_PHASE2A_EVIDENCE/p' "$OUT/run.log"
```

预期：`RUN_EXIT=0`；`OUT_DIR=/root/hip-graph-phase2a-audit-XXXXXX`；随后两行 sha256；再 `----EVIDENCE----` 后是证据块 JSON。
**若 `RUN_EXIT` 非 0，把 `run.log` 尾部 60 行也贴回。**

> `RUN_EXIT=${PIPESTATUS[0]}` 取的是 **Python 脚本**的退出码；写 `RUN_EXIT=$?` 会取到 `tee` 的退出码，把 Python 崩溃误判为成功。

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
cd /root/hipgraph-phase2a && python tools/validate_phase2a_v3.py "$OUT/result.json" --verbose 2>&1 | tee "$OUT/validator.log"; echo "VALIDATE_EXIT=${PIPESTATUS[0]}"
```

```bash
echo "----RESULT_JSON----"; cat "$OUT/result.json"
```

> **贴回清单（缺一不可）**：
> 1. §1 全部命令输出（worktree list、HEAD、merge-base、sha256、设备名、worktree 干净状态）。
> 2. §2 的 `--check` 全量输出 + `CHECK_EXIT`（须为 0）。
> 3. §3 的 `OUT_DIR`、`RUN_EXIT`（须为 0）、两行 sha256、证据块。
> 4. §4 的 `git_status.txt` / `git_head.txt` / `git_merge_base.txt` / `git_log_1.txt` / `script_sha256.txt` / `env.txt` / `validator.log` + `VALIDATE_EXIT`。
> 5. **§4 的 `result.json` 完整内容**（独立复算需要 `timing` 原始轮次，证据块里没有，必须贴全量 JSON）。

---

## 5. 最终验收规则（四态，审计员执行，不自动判定）

拿到上面全部证据后，按以下**四态**给最终判定：

| 条件 | 独立审计结论 |
|---|---|
| 所有性能/数值/生命周期门槛通过，**且 P5 strict 证据完整**（观测到 `hipGraphLaunch==calls`） | `PROCEED_TO_27_LAYER` |
| 任一正式门槛失败（含 N2） | `STOP` |
| 门槛本身通过但**仅靠 P5 fallback**（`weak_runtime_api_unobserved`） | `INCONCLUSIVE` |
| 原始数据缺失 / 运行身份与脚本 SHA256 不符 / 独立复算缺失或不一致 | `UNVERIFIED` |

> - 不能只依据脚本自报 PASS 判定；必须以 `tools/validate_phase2a_v3.py` 的独立复算为准（`VALIDATE_EXIT=0` 且输出 `VALIDATOR_MATCH`）。
> - 独立复算器只覆盖**已存在的 v3 门槛**；若候选引入新 N2 统计门槛（如 v4-R1），必须单独标版本并升级复算器，否则判定无效。
> - v3 的 STOP（N2 失败）在 v3 规则下成立，任何修订候选复测不取消该结论。
> - 即便 PASS，也只代表单层 MLP 候选可晋级 27 层验证；端到端收益需在 27 层集成后另行验证。
