# Phase 2A v3 独立复测 —— 服务器命令包（单行逐条粘贴）

> 审计结论前置：仓库已有一个自报的 "v3 PASS"（提交 `e927194`），但 `PHASE2A_V3.md` §5
> 仍写"复测证据尚未生成"，任务书也要求把 v3 视作**尚未独立验证**。因此本轮在**新的唯一目录**
> 里重新跑一次正式复测，并保留全部原始证据与退出码，供审计员独立复算（`VALIDATE_phase2a_v3.py`）。

## 0. 约定

- 每条命令**单行粘贴**，不要带 `root@...` 提示符，不要把屏幕输出贴回终端；卡在 `>` 续行按 `Ctrl+C`。
- 主工作区在队友分支，**绝不 `git switch`**；只在独立 worktree 里跑。
- 输出目录用**时间戳唯一目录**，**不覆盖** `/root/hip-graph-phase2a-v3/`（历史证据）。
- 每条命令把**输出原样贴回**（含退出码行）。退出码用 `echo "EXIT=$?"` 紧随其后单独一行。

---

## 1. 运行身份与预检（Phase A1 服务器侧）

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

（若 `/root/hipgraph-phase2a` 不存在，先停并贴回上面输出。若其 HEAD 不是 `2fdf58cdfc2d919210e7761a4d9749c48b4ae8c1`，先执行下面 fetch+checkout，再继续。）

```bash
git -C /root/hipgraph-phase2a fetch origin feat/hip-graph-decode && git -C /root/hipgraph-phase2a checkout --detach 2fdf58cdfc2d919210e7761a4d9749c48b4ae8c1 && git -C /root/hipgraph-phase2a rev-parse HEAD
```

（若 `origin` fetch 不通，把 `origin` 换成服务器上可用的 remote，例如 `github-xiandao`。）

```bash
git -C /root/hipgraph-phase2a merge-base HEAD origin/integration/fp32-optimized
```

```bash
git -C /root/hipgraph-phase2a log -1 --format='%H %s'
```

```bash
sha256sum /root/hipgraph-phase2a/tools/phase2a_mlp_graph_bench.py /root/hipgraph-phase2a/docs/analysis/hip-graph-decode/PHASE2A_V3.md /root/hipgraph-phase2a/docs/analysis/hip-graph-decode/PHASE2A_RESULTS.md
```

（修复后脚本 SHA256 必须为 `694F161346C771BC9467C5F92C804D29490F6B103F294F849FD0DC53B1A5882B`；对不上说明 worktree 不是修复版，先停。）

```bash
python -c "import torch,sys; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), sys.version.split()[0])"
```

```bash
ls -ld /root/hip-graph-phase2a-v3 2>&1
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

下面**一条命令**在同一个 shell 里完成全部关键步骤（避免跨行/跨粘贴变量丢失），直接整行复制粘贴：

```bash
set -o pipefail; OUT=/root/hip-graph-phase2a-v3-audit-$(date +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"; cd /root/hipgraph-phase2a && python -u tools/phase2a_mlp_graph_bench.py --model-dir /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium --output-root "$OUT" --batches 1,8 2>&1 | tee "$OUT/run.log"; echo "RUN_EXIT=$?"; echo "OUT_DIR=$OUT"; sha256sum "$OUT/result.json" "$OUT/run.log"; echo "----EVIDENCE----"; sed -n '/BEGIN_PHASE2A_EVIDENCE/,/END_PHASE2A_EVIDENCE/p' "$OUT/run.log"
```

预期：`RUN_EXIT=0`；`OUT_DIR=/root/hip-graph-phase2a-v3-audit-<时间戳>`；随后两行 sha256；再 `----EVIDENCE----` 后是证据块 JSON。**若 `RUN_EXIT` 非 0，把 `run.log` 尾部 60 行也贴回。**

---

## 4. 收尾取证（自包含，无需手动替换目录）

```bash
git -C /root/hipgraph-phase2a status --short --branch | head -40
```

```bash
cat "$(ls -dt /root/hip-graph-phase2a-v3-audit-*/result.json | head -1)"
```

> `ls -dt ... | head -1` 自动选中**最新**的 audit 目录下的 `result.json`（即 §3 刚生成的），无需手填时间戳。

> **贴回清单（缺一不可）**：
> 1. §1 全部命令输出（worktree list、HEAD、merge-base、sha256、设备名、`ls v3` 目录结果）。
> 2. §2 的 `--check` 全量输出 + `CHECK_EXIT`（须为 0）。
> 3. §3 的 `RUN_EXIT`（须为 0）、`OUT_DIR`、两行 sha256、证据块。
> 4. §4 的 `git status` 输出。
> 5. **§4 的 `cat` 输出的 `result.json` 完整内容**（独立复算需要 `timing` 原始轮次，证据块里没有，必须贴全量 JSON）。

拿到这些后，审计员在本地用 `VALIDATE_phase2a_v3.py` 对 `result.json` 做独立复算，再给最终判定。
