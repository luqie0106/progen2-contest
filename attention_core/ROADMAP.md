# Attention 后续优化计划

## 低精度 Attention Core 对照实验结果（2026-10-30）

本节记录 `feat/sdpa-fp16` 分支上完成的四组对照；结论是**低精度路线在 gfx936 上关闭**。

### 环境与方法

- 环境：Torch 2.4.1，`torch.version.hip=6.1.25065`，设备 `BW gfx936:sramecc+:xnack-`，容器镜像 `jupyterlab-pytorch:2.4.1-ubuntu22.04-dtk25.04-py3.10-devel`。
- 基线分支：`origin/feat/attention-core`（HEAD `09aa63c`）；本实验分支 `feat/sdpa-fp16`。
- 改动：仅给 `attention_core/core.py` 增加 `precision` 维度——在进入 `F.scaled_dot_product_attention` 之前把 Q/K/V cast 成 FP16/BF16，SDPA 输出再 cast 回原 dtype。投影、RoPE、KV cache 和其余模块保持 FP32，默认 `fp32` 与原行为完全一致；`baseline/`、模型源码、评测与一致率规则均未修改。
- 开关：`PROGEN_ATTN_DTYPE=fp32|fp16|bf16`（`PROGEN_ATTENTION_BACKEND` 仍为 `sdpa-math|sdpa-flash`）。
- 每组：四个负载、warmup 3 次、测量 5 次，沿用既有 Benchmark 与一致率规则；准确率为与 `public_cases.json` 的 `reference_outputs` 逐 token 匹配率。

### 耗时（5 次算术平均，秒）

| 配置 | 1/32/256 | 8/32/256 | 4/32/512 | 4/512/64 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 9.003 | 8.938 | 17.79\* | 2.362 |
| SDPA Math FP32 | 8.358 | 8.337 | 16.734 | 2.217 |
| SDPA Math FP16 | 8.822 | 8.785 | 17.687 | 2.314 |
| SDPA Flash FP16 | 8.277 | 8.186 | 16.597 | 2.171 |
| SDPA Flash BF16 | 8.318 | 8.219 | 16.672 | 2.199 |

\* 该格只保留了第 5 次观测值 17.792657，其余四次未留在日志视图中；权威均值可由本轮 `result.json` 重新汇总。

### 生成一致率

| 配置 | 1/32/256 | 8/32/256 | 4/32/512 | 4/512/64 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 100% | 100% | 100% | 100% |
| SDPA Math FP32 | 100% | 100% | 100% | 100% |
| SDPA Math FP16 | 100% | 100% | 100% | 100% |
| SDPA Flash FP16 | 100% | **96.24%**（1971/2048） | 100% | 100% |
| SDPA Flash BF16 | 100% | **≈73%**（67.82%–78.32%） | **≈68%**（60.60%–71.34%） | 100% |

### 四条结论

1. **SDPA 接口本身的收益与精度无关。** `baseline → Math FP32` 在四个负载上快 6%–7%，一致率全为 100%。这部分是本轮唯一可以直接采纳的收益。
2. **单独降精度是负收益。** `Math FP32 → Math FP16` 反而慢约 5%（例如 8.358 → 8.822）。原因是每层需为 Q/K/V 各做一次 fp16 拷贝、输出再做一次 fp32 拷贝，而 Math 后端在 FP16 下没有加速。准确率仍为 100%。
3. **FP16 Flash 内核确实生效，但换不来可用的一致率。** 相对 `Math FP16` 快 6.2%–6.8%，证明融合内核有效；相对 `Math FP32` 只快 0.8%–2.1%，拷贝与后端切换吃掉了大部分收益。代价是 `8/32/256` 稳定丢 3.76%（五次均为 1971/2048，可复现）。
4. **BF16 Flash 明显更差且不可复现。** 同一配置、同一输入连续五次结果在 67.82%–78.32% 之间波动，说明存在对执行顺序敏感的数值不稳定，不满足确定性输出要求。

### 关键归因

| 配置 | dtype | 内核 | 8/32/256 一致率 |
| --- | --- | --- | ---: |
| SDPA Math FP16 | fp16 | bmm + softmax | 100% |
| SDPA Flash FP16 | fp16 | Flash 融合内核 | 96.24% |

两组 dtype 完全相同，唯一变量是内核。因此**一致率损失来自 Flash 内核自身的数值行为，而不是 FP16 转换**。据此不采用"加宽累加精度即可修复"之类的后续尝试。

### 内核证据（`--profile`，FP16）

- prefill `32×32`（causal）：`aten::_flash_attention_forward` + `flash_fwd_kernel<Flash_fwd_kernel_traits<96, 64, 64, 4, ..., cutlass::half_t, ...>>`
- decode `1×256`：`flash_fwd_splitkv_kernel` + `flash_fwd_splitkv_combine_kernel`（decode 专用 split-KV 路径）
- prefill `512×512`（causal）：`flash_fwd_kernel<...>`
- 三组均无 `bmm` / `softmax` / `gemm`，说明没有回退到 Math。BF16 只验证了可派发（`OK`），未单独抓取内核名。

### 判定与后续

- **低精度 Attention Core 在 gfx936 上不可用**：要么准确率达标但无速度（Math FP16），要么有速度但准确率不达标（Flash FP16 / BF16）。
- 后续回到路线一的 FP32 方向：RoPE 缓存、KV 预分配与写入、FP32 Attention Core 融合内核。这些不改变数值契约，没有一致率风险。
- 本轮 baseline 比 2026-10-28 那轮快 5%–7%，说明两次会话的机器状态不同；**跨会话耗时不可直接比较**，本表只能在同一轮内部做相对比较。

### 复现

```bash
cd /root/progen2-contest
python -u tools/benchmark_inference.py --submission baseline --warmup 3 --repeat 5 --output-root /root/run/1-baseline
env PROGEN_ATTENTION_BACKEND=sdpa-math  PROGEN_ATTN_DTYPE=fp32 python -u tools/benchmark_inference.py --submission attention_core --warmup 3 --repeat 5 --output-root /root/run/2-math-fp32
env PROGEN_ATTENTION_BACKEND=sdpa-math  PROGEN_ATTN_DTYPE=fp16 python -u tools/benchmark_inference.py --submission attention_core --warmup 3 --repeat 5 --output-root /root/run/3-math-fp16
env PROGEN_ATTENTION_BACKEND=sdpa-flash PROGEN_ATTN_DTYPE=fp16 python -u tools/benchmark_inference.py --submission attention_core --warmup 3 --repeat 5 --output-root /root/run/4-flash-fp16
env PROGEN_ATTENTION_BACKEND=sdpa-flash PROGEN_ATTN_DTYPE=bf16 python -u tools/benchmark_inference.py --submission attention_core --warmup 3 --repeat 5 --output-root /root/run/5-flash-bf16
```

本轮原始结果留在服务器 `/root/run/`，打包为 `/root/sdpa-fp16-results.tgz`（含五组 `result.json`、`bench.log` 与 Flash 探针日志）。`data/` 不进 git。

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

**2026-10-30 更新：第 2、3 项已执行，结论见本文开头的对照实验结果——低精度 Attention Core 不可用，本条路线关闭。** 第 4、5 项（投影 / MLP 混合精度、INT8）未执行，且在当前一致率要求下不具备可行性。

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
