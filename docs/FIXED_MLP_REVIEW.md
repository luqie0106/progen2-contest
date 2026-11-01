# 下一轮仅验证固定实际第0层MLP输入

验收状态：跨次层边界定位通过；MLP内部根因、FP16 Attention翻转因果证明均待验证；低精度方案尚不满足集成条件。数值变化的起源与传播机制是两个问题，第100步的层顺序不是整个自回归过程的时间顺序。

`tools/probe_fixed_mlp.py` 仅做P0：在原审查分支、干净且锁定的提交上，用同一BW DCU、B8、原输入及相同参数，按保存的FP32 Token历史生成至第100步，直接捕获第0层MLP实际调用入口。保存完整输入与fc_in/fc_out的weight和bias、原dtype/shape/stride/storage_offset、参数内容SHA256、模块源码hash和实验配置。Attention scope=attn/dtype=fp16保持原实验配置，MLP参数保持原FP32。

生成结束后脱离生成循环，对相同MLP入口执行20次原MLP，分别捕获fc_in输出、GELU输出（fc_out实际输入）、fc_out输出及dropout后的最终输出。同时单独固定各算子的实际输入，独立重复fc_in、原激活函数和fc_out，区分上游传播与局部操作变化。参数前后内容hash必须相同。回放保留stride/storage_offset；新分配地址与原始地址、存储别名或缓存状态不保证相同。

本轮不测性能、不改Benchmark、集成分支或精度范围，不做输出回注，也不推断Split-K。若出现局部不一致，下一步才检查对应算子的实际算法/Kernel/归约选择；若全部一致，则回到完整生成执行状态、缓存、并发与Hook时序。任何回注实验必须同时控制前序KV数值和Token历史；本工具不实现回注。

服务器更新并确认工作树干净后执行CPU测试：

```bash
cd /root/progen2-precision-review
git status --short --branch
git fetch origin codex/low-precision-review
git switch --detach origin/codex/low-precision-review
git rev-parse --short HEAD
ls -lh tools/probe_fixed_mlp.py tools/check_fixed_mlp.py
python tools/check_fixed_mlp.py
```

DCU空闲后执行一次采集和固定输入局部重复；默认输出必须显式指定共享盘：

```bash
TMPDIR=/public/home/xdzs2026_b0651/precision-tmp PYTHONDONTWRITEBYTECODE=1 \
python -u tools/probe_fixed_mlp.py \
  --source-run /root/run/precision-point-repeats/20261031T074327Z-detached-5z8rlx8k \
  --repeats 20 --warmup 2 \
  --output-root /public/home/xdzs2026_b0651/fixed-mlp
```

用本轮实际目录运行 `python tools/probe_fixed_mlp.py --check <实际目录>`，离线重算参数/输入hash及局部重复统计。该核对只证明保存数据一致，不证明设备算法或原生无Hook路径正确。保留snapshot.pt、replays.pt、generation_capture.pt及metadata/summary，再取回分析。观察次数不作翻转概率。
