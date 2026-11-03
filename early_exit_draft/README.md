# Early-exit Draft Gate 0 / Gate 1

基点：远端检查于 2026-11-03 完成，最新稳定 integration 仍为
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`。入口为
`submission/solution.py -> long_kv_attention.solution.Solution`。
本分支只增加实验驱动、统计工具和结果记录，不改变生成入口、参考实现、权重或多 Token 分支。

当前结论：**NO_GAIN（真实 gfx936 Gate 0 未通过冻结快筛门槛，停止）**。
执行提交 `ec3a24bf88b735b930e1bcc1e2a747d55a548b6b`，退出码 0；
Torch 2.4.1 / HIP 6.1.25065、FP32 highest、TF32 disabled。
全部 12 行的合法 logits、逐位置排名及指标已离线复核通过；Gate 1 未运行。
本次报告提交不改变执行代码，不将报告提交号重标为硬件测量提交。

Load2 历史最慢行的第 21 层 Top1 仅 47.27%，K16 模拟推进 1.842 Token/轮，
未达到 50% 和 2 Token/轮的冻结门槛。Load3 全程指标受长重复尾部抬升；
两条最慢行共有的前 198 个输出位置，第 21/24 层 Top1 仅 32.32%/47.98%。
不继续开发完整 Self-speculative Decoding；没有新增 DCU 运行。

完整表、解释性分段和证据边界见
[复核报告](../docs/analysis/early-exit-draft/early-exit-review.md)。
同目录保存 [全部行指标](../docs/analysis/early-exit-draft/early-exit-per-row.csv)、
[离线复核记录](../docs/analysis/early-exit-draft/early-exit-audit.json)。
原始包含逐位置 logits 和加载的模型源码，保留于服务器和本地，不纳入本次 Git 推送；
其确切路径与 SHA-256 已记录在复核报告中。

## 运行

完整可复制命令见交付的 SERVER_RUN.md。工作副本和产物都位于个人 results。
已有 Python/HIP 环境直接运行，不额外安装或升级框架：

```bash
bash tools/run_early_exit_screen.sh --assets /root/progen2-contest/progen2
```

先确认同一 DCU 无其他实验占用。脚本自动保存日志、退出码、执行 SHA、环境、
加载的模型源码、合法 logits、逐位置排名、逐行统计、成本样本和 REPORT.md，
成功或失败均打包 tar 并打印 EVIDENCE_TAR，权限按现有 run_storage 设为 777。
缓存置于本轮目录，排除在包外。没有静默捕获回退或自动重试。
离线核对：`python tools/check_early_exit_results.py <日志打印的 RUN_DIR>`。

## Gate 0

覆盖 Load2 的全部 8 行和 Load3 的全部 4 行。现有多 Token 分支 README 的
最慢行均为索引 1，报告单列；所有其他行也保存在 JSON。
先用未修改 integration Graph 完整生成并严格比较公开参考；再在相同前缀上执行
真实 prefill 和当前 integration direct `_step`，每个输出必须与 Graph 完全一致。
不使用全序列 teacher forcing 代替真实 Decode，不改变 Attention/RoPE/KV 路径。

Prefill 从 Block 输出读取残差状态；Decode 绕过 Block.forward，因此从当前
`_compiled_tail` 的返回值读取第 1--26 层的残差 h；第 27 层从真实 ln_f 输入读取。
每一步要求 compiled tail 恰好调用 26 次，改变此边界将报错停止。
读取结果另外应用原 ln_f 和原 lm_head。27 层必须给出完全相同的 Greedy Token。
中间头的额外计算只用于观察，绝不计入推理性能。

真实结构为 `x=ln_1(h); h=attention(x)+mlp(x)+h`，不是串行两次归一化。
最终 `ln_f -> lm_head -> allowed_ids argmax`。合法集为既有 AMINO_ACIDS 顺序的
20 个 Token；稳定排序按该顺序打破同分，与 argmax 首项规则一致。

每行记录 Top1/2/4、最大正连续命中段的完整直方图、均值/中位数/P90/最大值；
零命中比例定义为未命中的位置占比。K4/8/16 逐行模拟，末轮输出截断，
另以各行完成轮数最大值计算批量推进，避免平均行指标掩盖最慢行。
这些模拟明确标为 oracle-context，不能称为自回归 Draft 接受率。

预先冻结的快速筛选启发式：在 N=9/12/15/18/21 中，两个负载的最慢行
Top1 均至少 50%，且两个负载 K16 批量模拟推进均至少 2。
按深度由浅到深选至多 3 层；6/24/27 仍测能力，不作成本候选。
无候选则记实验启发式 NO_GAIN 并停止。这是本轮快速淘汰标准，不是数学上
证明任何更复杂系统均无收益。只有 24/27 层有效也不晋级。

## Gate 1

仅 Gate 0 晋级时运行。临时截断同一个实例的 blocks 和 transformer.h，
参数和原 `_step` 不变；compiled tail 的末层分支随 blocks 长度正确结束。
退出上下文恢复完整 27 层并丢弃截断 Graph，不修改完整验证实现。

对两个完整批次，在生成的早期、中期、尾部各取一个起点，所有行同时覆盖。
先完整模型计算真实已提交前缀 KV；截断 Prefill 与其前 N 层 KV 必须逐元素
完全相等才允许复用。这基于 ProGen2 单向前层独立于后层的真实结构，
且共享的是历史真实前缀，不是 Draft 的错误尾部。每个窗口复制至独立静态
Draft Cache，实际测量清零、复制和状态初始化。不同起点没有混用 Cache。

测量 N 层 Prefill，K=1/4/8/16 的 Eager/Graph 总时间（一次预热+三次样本），
K1 即 Draft 单步。每轮 Draft 后续输入由原 `_step` 自己更新；没有输入真实未来 Token。
Eager/Graph/重复调用 Token 必须一致。接受长度由真实目标轨迹和完整模型
对 `[pending,candidates]` 的验证双重确认；只统计首次拒绝前的连续接受。

完整验证调用现有安装模型的 forward，固定已提交动态 KV；分别计 Eager 和
Graph，捕获失败直接停止并保留 INCONCLUSIVE。这是同轮实际验证成本，
未复制、合并或修改已有多 Token 实验分支。两条验证路径 argmax 必须相同。
同轮原 integration 单步 Graph 成本和完整生成时间也分别记录。

报告 effective_ms/token 为 `(实测 Draft K + 实测 Verify Graph + 实测 Draft KV复制)/
批量共同推进`，使用所有行最小接受长度作保守锁步推进。该方式不实现行压缩或独立提交。
尚未包含主机接受判定/同步、完整模型 KV commit 和回滚；所以它是乐观成本估计。
所有采样配置连该乐观估计都不及同轮单步 Graph，则 NO_GAIN 并停止；
存在潜在收益仍为 INCONCLUSIVE，等待必要状态成本和更多接受窗口证据，
绝不据此声称已完成端到端加速或硬件验收。

本轮没有完整 Self-speculative Decoder，工具不会输出未经证实的 PROMISING。

## 本地验证范围

`python tools/check_early_exit_logic.py`：8,184 个有限命中轨迹/窗口组合，
末轮推进、跨行统计、合法 Token 同分规则通过。语法和 --help 通过。
这些都是本地检查，不能替代服务器模型、数值正确性、Graph 或性能验收。
