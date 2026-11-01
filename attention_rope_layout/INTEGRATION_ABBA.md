# FP32 integration + Attention RoPE ABBA

组合分支：`exp/fp32-attention-rope`。从 `integration/fp32-optimized`
的 `40c8d8c` 创建，真实 merge `codex/attention-rope-layout` 的 `262caa9`。
运行时与既有候选 `4605031` 相同；本分支仅适配运行脚本并增加离线复算入口。

- A：`rope_fp32_fused_mlp`，已有 FP32 Math SDPA / expanded fused RoPE / custom GELU。
- B：`attention_rope_layout`，在 A 上让 RoPE Kernel 写完整 head，省掉 RoPE 后的拼接。
- 两者均为 FP32、native QKV、动态 KV，compile/KV 预分配关闭。
- A1 → B1 → B2 → A2；四个完整负载，各 3 次预热、5 次测量，无 Profiler。
- 原 baseline、公开测试、Benchmark 计时和一致率规则保持不变。

## 服务器执行

先查看分支、工作区和现有任务；若存在修改或相关任务，按实际情况处理，
不 reset/stash，不自动停止、恢复任务。脚本在前台运行，全程保持连接，勿 Ctrl+Z。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin integration/fp32-optimized codex/attention-rope-layout exp/fp32-attention-rope
git switch exp/fp32-attention-rope
git pull --ff-only origin exp/fp32-attention-rope
git log -3 --oneline
ls -lh attention_rope_layout/solution.py tools/rerun_attention_rope_layout.sh tools/check_attention_rope_abba.py
jobs -l
ps -eo user,pid,ppid,stat,etime,args
bash tools/rerun_attention_rope_layout.sh
```

脚本打印本轮 `Results: .../repeat.XXXXXX`，自动保存四阶段 JSON、日志、进程快照、
本轮 commit、退出码，以及 `abba-review.json`。运行前检查运行时及固定输入仍与
`4605031` 相同；不重新执行 HIP 算术检查、logits 捕获或 Profiler。

离线复算只读本轮保存的结果，不运行模型。将下面路径替换成此次实际目录：

```bash
python tools/check_attention_rope_abba.py /本轮实际输出目录/repeat.XXXXXX
tar -czf /本轮实际输出目录/repeat.XXXXXX.tar.gz -C /本轮实际输出目录 repeat.XXXXXX
```

请回传整个本轮压缩包。Token 检查通过不等于性能验收；应保留全部计时，
检查每负载两次配对方向、总体耗时、A/B 进程间漂移和慢样本。
离线脚本不会凭汇总数自动宣布稳定收益；进程快照也不证明全程无争用。
这是开发 Benchmark，不是比赛正式成绩。
