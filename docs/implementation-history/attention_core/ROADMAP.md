# Attention 后续优化计划

## 当前结论（2026-10-28）

以下为用户回传的真实 DCU 日志结果；本地没有 DCU。

- 环境：Torch 2.4.1，`torch.version.hip=6.1.25065`，构建信息中的 HIP Runtime 为 6.1.25085；设备 BW，`gfx936:sramecc+:xnack-`，约 64 GiB 显存。
- 已应用 SDPA 接口，保持 FP32；Math 可运行，Auto 的 8 Token 报表仍有每次 Attention 两次 `bmm` 和一次 `_softmax`，符合 Math 路径，未见融合 Attention 的证据。
- 当前 Torch 提示未编译 Memory Efficient Attention。强制 Flash 探针明确拒绝 FP32 Q/K/V，要求 Half/BFloat16，最终报 `No available kernel`。这不能证明设备是否支持其他精度的 Flash，也不能靠隐藏警告、设置后端开关或通用 `pip install -U torch` 解决。
- Math 和 Auto 的真实设备数值检查各通过 36 次短 Attention forward，KV 逐位一致，最大绝对误差均约 4.76837158e-7。
- Baseline、original、sdpa-math、sdpa-auto 四种配置完成四负载 Benchmark，每负载 warmup 3 次、测量 5 次，生成一致率全部为 100%。

五次测量的算术平均耗时（秒）：

| 负载 B / L / G | Baseline | original | SDPA Math | SDPA Auto | Auto 相对 Baseline 耗时降低 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 32 / 256 | 9.493579 | 9.391643 | 8.962476 | 8.869699 | 6.57% |
| 8 / 32 / 256 | 9.516596 | 9.422654 | 8.941020 | 8.843113 | 7.08% |
| 4 / 32 / 512 | 19.210325 | 19.147161 | 18.196468 | 17.784766 | 7.42% |
| 4 / 512 / 64 | 2.491961 | 2.517840 | 2.337782 | 2.344396 | 5.92% |

本轮输出根目录为服务器 `/root/progen2-contest/data/attention-core.9HNQFG`。
original、Math、Auto 的 8 Token Profile 离线 accounting 检查均通过，模块时长覆盖率分别约 99.74%、97.96%、98.00%，归属仍为 partial。
Accounting 通过只证明已捕获数据守恒；短窗口包含 prefill，不能作为完整 Benchmark 成绩。
Auto 与 Math 的小幅耗时差异尚未完成归因，不据此宣称 Auto 使用融合内核。

## 路线一：保持 FP32，优先减少调度、拷贝和重复计算

当前配置为 27 层、hidden size 1536、16 heads、head dimension 96、rotary dimension 48。
优化必须覆盖实际 prefill 和单 Token decode；大矩阵吞吐提升不保证小 batch decode 提速。

| 候选工作 | 实现边界 | 需要证明的收益与语义 |
| --- | --- | --- |
| Q/K/V 布局 | 先使用已有 native / contiguous 对照；不改变投影结果的解释 | 实际投影按 8 组分别拆 Q、V、K，不是全局 Q、K、V。计入 contiguous 和输出 merge 的全部代价，确认拷贝是否减少 |
| RoPE 缓存与融合 | 独立实验缓存位置 sin/cos，再尝试 HIP C++ 融合旋转和输出写入 | 保留 rotary dimension、配对方式及 KV offset；验证跨调用、不同长度和缓存边界，分别衡量缓存与融合收益 |
| KV 预分配与写入 | 独立实现请求内缓存管理，保持外部 generate 接口 | 减少逐步 cat 的历史数据拷贝；校验有效长度、请求重置、不同 batch 和容量边界，读取时不可暴露未写入区域；内部缓存契约变化需单独验证 |
| FP32 Attention Core | 先实现单 Token decode 的 QK / scale / softmax / AV，再独立评估 prefill 分块融合 | 使用支持 gfx936 的 HIP C++ 工具链；保持 FP32 输入、累加和输出，检查稳定 softmax、实际 strides 和 D=96。记录归约顺序变化导致的误差；不能承诺逐位一致 |
| GELU 等逐元素融合 | Attention 之外另开实验，按已有真实模块和算子统计选取目标 | 保留现有 GELU 公式，验证输出与生成一致率；没有测量证据时不宣称它是瓶颈 |

自定义算子需先明确对齐对象：原始 `_attn` 的有限 -1e9 mask，或本实验 SDPA 的 -inf mask。
覆盖方形 prefill、单 Token decode、多 Token cached chunk 的右下角 causal 语义；不把两种 mask 在任意极端输入上视为完全等价。
若实现在线 softmax / 分块归约，需专门验证其数值变化。
FP32 融合内核在该设备上的可行性和收益尚未验证，不能把通用 CUDA Flash 实现直接视为可移植结果。

## 路线二：后续可选的精度实验

此节仅记录候选方向，不授权或启用降精度。当前基线和 Attention 实验继续保持 FP32。
实施前需确认竞赛规则及用户对独立精度实验的授权；不得修改 FP32 baseline、公开测试或一致率计算规则来适配结果。

1. 先做分阶段误差诊断：区分投影、Attention Core、MLP 的误差，并观察 logits 与 greedy token 分歧；短张量 allclose 不能替代完整生成验收。
2. 若允许，先尝试仅 Attention Core 的 BF16 / FP16 输入、FP32 累加及 FP32 输出；其余模型保持 FP32。实际累加策略必须由后端契约或实现确认，不能仅凭输入输出 dtype 推断。
3. 在实际设备探测低精度 Flash 的编译、架构、head dimension、stride 和 mask 支持。当前 FP32 拒绝信息不代表转换 dtype 后必然可用；转换和布局开销必须纳入端到端计时。
4. 若局部方案不足，再独立考虑投影 / MLP 混合精度及 KV 缓存低精度。BF16 的指数范围和 FP16 的有效精度各有取舍，必须用真实模型验证，不能预先承诺一致率。
5. INT8 / 更低位量化属于更远期的独立路线，需要校准、设备算子支持和完整序列验证，当前没有已验证实现或收益。

## 实验顺序与验收

- 每次只改一个因素，保留 original、现有 SDPA FP32 对照；新实现放在独立实验配置或目录，错误明确报出，不静默降级或自动重试。
- 先用真实模型形状做算子检查：prefill / decode / cached chunks、native strides、边界长度、输出 dtype、误差及 KV 行为。只记录有意义的容差和失败样例。
- 再执行现有完整四负载 Benchmark，保持原计时、一致率规则，记录逐次耗时、same/total 和 token 分歧；以本轮 100% 作为已观察对照，不把格式有效等同于数值验收。
- 性能同时记录端到端耗时和峰值显存；微基准须包含必要的转换、分配、缓存更新与同步开销。不能用单个 kernel 的提速代替 generate 提速。
- 需要归因时复用现有 Profiler，先跑 8 Token CPU+DCU 短窗口，再对本轮新目录运行离线 accounting；按 `docs/PROFILING.md` 解读 partial 和嵌套 Total，不更改归属算法来改善展示数字。
- 升级 Torch / HIP 或替换厂商包前，先确认 gfx936 和目标精度支持，并在独立环境验证；保留当前可运行环境。环境变化后重新执行数值和完整 Benchmark 验收。

本文件记录计划和回传证据，没有实现上述新算子或精度变更。
