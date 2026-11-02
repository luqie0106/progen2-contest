# 20261101-164536 MLP native routing 消融审查

结论：本轮真实 DCU 测量完整结束，但原候选及所有轻量诊断组均未显示可晋级的 MLP 净收益。保持当前集成入口，暂停本实现的晋级与合并；若继续，优先重新设计 phase 传递与 routing/fallback 接口。

## 身份与证据完整性

- 原包 `data/20261101-164536.raw-results.tar.gz`，SHA256 `be9bb725d0e26624a07b2c0220f9864c7b3d0671410230eaf37f35d8fd90d1e4`。原包未改动。
- 分支 `feat/mlp-native-routing-overhead`，HEAD `a6a111118c8b5440879650f392b9f5a97aad4edc`，运行工作区干净，190 个源码哈希与本地该 HEAD 一致。
- Torch 2.4.1、HIP 6.1.25065、BW/gfx936；FP32，TF32=false，matmul=highest，TunableOp 关闭。
- 状态 COMPLETED / MEASURED；378 次 plan 请求共享 54 个唯一 plan，安装完成。此前安装阻塞本轮未再出现；不能由此单独证明此前错误的具体资源根因。
- 保存的 14 个证据文件哈希核对通过。24 输入 × 3 target × 2 scope = 144 组；27,648 条 leg 全部存在，每组 12 block × 8 mode × 2 leg，反向顺序及模式覆盖核对通过。192 条入口记录符合 A/B 走 ATen、C 系 decode 走 native / prefill 走 ATen。

原离线检查器在本机 Python 3.14 执行时于 statistics 字典精确相等断言失败，不能记为原检查器 PASS。独立逐项重算全部 144 组统计发现 280 个浮点叶值不同，最大绝对差 8.881784197001252e-16，无超过 rel_tol=1e-12 / abs_tol=1e-10 的差异。示例为 stdev/CV 末位舍入；与服务端 Python 3.10.16 的统计实现差异一致，未发现影响结论的统计差异。未修改检查器或原始数据。

## 数值边界

576/576 局部数值检查通过（rtol=1e-4、atol=1e-5、finite）。最大绝对差 3.0517578125e-05；近零分母处最大相对差 2.25，不能把 allclose 当作逐 bit 相同。连 A 自身重复调用也只有 24/72 项逐 bit 相等（fc_in），因此当前差异不能全部归因于 native。原包不足以给出逐项重复性分布或其硬件根因。
短捕获只有 qkv_fp32_optimized 控制入口四负载各两步生成，34/34 Token 相同。候选完整 Token、正式 Gate2 晋级及完整 Benchmark/ABBA 均 NOT_RUN；不能继承旧候选验收。

## MLP 墙钟结果

A=原始 MLP；B=保留包装但强制 ATen；C=冻结 native 候选。下表为三个代表层的均值，单位 us。百分比为各层配对 block 相对变化的范围，正号表示变慢。两种 scope 分开解释。

| Scope | 负载/阶段 | M | A | B | C | C 比 A 慢 |
|---|---|---:|---:|---:|---:|---:|
| gate2 | load1 decode | 1 | 175.74 | 213.62 | 180.66 | +2.59%～+3.01% |
| gate2 | load1 prefill | 32 | 181.94 | 218.07 | 218.04 | +19.70%～+19.99% |
| gate2 | load2 decode | 8 | 177.85 | 215.66 | 185.49 | +4.29%～+4.31% |
| gate2 | load2 prefill | 256 | 376.87 | 377.42 | 378.55 | +0.36%～+0.55% |
| gate2 | load3 decode | 4 | 179.56 | 217.46 | 186.87 | +3.99%～+4.20% |
| gate2 | load3 prefill | 128 | 383.47 | 386.48 | 386.21 | +0.07%～+1.66% |
| gate2 | load4 decode | 4 | 178.97 | 217.65 | 186.88 | +4.38%～+4.49% |
| gate2 | load4 prefill | 2048 | 2292.82 | 2295.15 | 2295.25 | -0.04%～+0.20% |
| phase_envelope | load1 decode | 1 | 177.20 | 236.71 | 203.44 | +14.69%～+14.89% |
| phase_envelope | load1 prefill | 32 | 183.66 | 239.64 | 239.43 | +30.09%～+30.53% |
| phase_envelope | load2 decode | 8 | 180.30 | 239.93 | 209.13 | +15.70%～+16.43% |
| phase_envelope | load2 prefill | 256 | 376.64 | 378.40 | 377.94 | +0.19%～+0.51% |
| phase_envelope | load3 decode | 4 | 181.24 | 240.84 | 209.32 | +15.26%～+15.65% |
| phase_envelope | load3 prefill | 128 | 383.62 | 386.69 | 386.27 | +0.45%～+0.99% |
| phase_envelope | load4 decode | 4 | 180.36 | 240.17 | 209.12 | +15.76%～+16.22% |
| phase_envelope | load4 prefill | 2048 | 2293.35 | 2296.00 | 2294.86 | +0.01%～+0.16% |

gate2 decode 的 12/12 场景：A→B 增加 37.03～39.11 us；B→C 减少 29.87～34.15 us（13.87%～16.03%），但 C 相对 A 仍增加 4.49～7.97 us（2.59%～4.49%）。三种配对方向在这 12 场景的各自 95% block bootstrap CI 均排除零。本轮支持“native 替换有局部收益，被当前包装路径总开销抵消”；不能据此推算裸 GEMM/kernel 收益。
phase_envelope decode 的 C 比 A 慢 14.69%～16.43%。相对 gate2，额外包装惩罚的描述性差分约 20～23 us；该 envelope 仅模拟 signature.bind / ContextVar 机制，不是完整 Transformer block 测量，不能外推完整模型回退百分比。
prefill M=32 的 C 比 A 慢 19.70%～19.99%（35.71～36.43 us），且 B≈C，三层 B→C CI 均含零；入口证据确认两者均走 ATen。此前约19%异常已复现，并定位到包装/fallback 路径的整体开销，不是该场景执行 native GEMM 引起。M=128/256/2048 大部分差异更小、部分 CI 含零，不作跨大小一致回退的结论。

## 单因素诊断与归因

- 去 Counter：gate2 decode 中 C_no_counts 相对 C 快 3.42～5.61 us（1.92%～2.97%），12/12 CI 排除零。它只解释部分损失，不能认定 Counter 是最大来源。
- 进一步按同样12-block/3000-bootstrap口径计算 A→C_no_counts：仍慢 0.38%～1.54%，12/12 CI 均排除零；phase_envelope 下仍慢 12.20%～13.62%。仅去计数不足以构成生产候选。
- C_inline 在 gate2 decode 中再慢 4.08%～5.04%（7.58～9.00 us）；B_inline 也更慢。静态复核发现 inline 会将函数内局部 weight/bias 访问替换为重复 self.weight/self.bias 属性访问，不能将此实验解释为只去掉一个 Python frame，或断言函数调用本身必然更快。
- C_run 在 gate2 decode 中再慢 0.33%～1.23%（0.62～2.20 us），本轮不支持该替换。它同时引入 Python solution 查表，不能据此拆出单独 validate/map 成本。
- 单独 Linear 的墙钟不应相加解释完整 MLP：例如 decode fc_in 的 A/B/C 几乎相同（A→C -0.44～+0.11 us saving），fc_out 的 A→C -0.27～+0.90 us saving，而完整 MLP 呈稳定回退。作用域改变可能改变 CPU enqueue 与设备执行的重叠，当前没有设备事件证据支持更细归因。
- 未测 GPU events、Runtime/Launch 分项；native allocation、bias copy、stream 与检查的各自贡献仍 Unknown。host_enqueue 不是纯 CPU 时间。

## 决策

本轮足以拒绝直接晋级当前 C、C_no_counts、C_inline、C_run；无需对这些未满足局部净收益的实现直接运行完整 ABBA。若继续 native 路线，应先做接口级重新设计，减少每个 Linear 的通用检查/属性访问及 block phase 解析，保持原 FP32、solution 和安全语义；新候选必须独立数值检查、完整 Token、24 场景 Gate2，再决定 ABBA。该建议不代表已证明 native 后端无优化空间。
本次仅新增离线审查报告及派生索引，未修改生产入口、统计实现、native 实现、Profiler 或计时规则；提交与推送按用户授权执行，未进行合并。详细配对值及 CI 见同目录 comparisons.csv，审查元数据见 audit.json。
