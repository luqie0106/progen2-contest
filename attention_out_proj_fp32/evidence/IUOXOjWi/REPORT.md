# Attention out_proj FP32 首轮真实 DCU 审核

结论：**NEED MORE EVIDENCE**。已采集 decode 的上游 layout 整理方向判 **NO ISSUE**；prefill 存在真实复制。out_proj 的 native solution 方向有约 20–30 μs 的 kernel 预算值得做受限 P0 能力确认，但尚未枚举 solution、实现候选或完成候选 A/B，不能称为性能优化成功或 Default 最优。

## 身份与可复算性

- 运行提交 `a3defa5412172da20d87212f4174069a2ee0965d`，集成基点 `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`。
- 当前入口 `qk_joint_rope`，Math SDPA/native layout；不是 MLP fc_out 测量。Torch 2.4.1 / HIP 6.1.25065 / gfx936 / CPU threads=1 / tf32=false / highest precision；timing 环境无已记录的调优覆盖。
- timing 22.946 s、trace 26.751 s，均退出 0；服务器审核退出 0，本地重新生成 review 内容逐项相同。
- 原包 `capture.IUOXOjWi.tar.gz` SHA256 `6b2feb11f8e254cb2590f231cb2a643dca9e10be99f3affd987d40e8ad766c65` 与截图一致。原包在本机 `C:/Users/wl/Desktop/运行结果/`。
- 两阶段各 419 个 tracked 文件 SHA256 与运行提交 Git blob 逐项相同；并非仅检查 commit 字符串。
- 48 份真实 tensor 包在 CPU 读取复核：shape/stride/dtype/offset/storage bytes/finite、source/input storage 共享关系和原始 merge 结果全部符合记录。未在 CPU 重算 GEMM，未改变原数值基准。权重文件哈希随包保存，但没有在本轮独立重读服务器权重文件。
- 附件 raw-evidence-without-real-tensors.tar.gz 包含原 JSON、28 份原始 Trace、rocBLAS 日志、27 份完整 drift 输出及日志；仅排除 48 份大型 real_tensor 文件，完整原包仍保留。subset 哈希见 archive_identity.json。

## 真实边界与布局

实际边界仍是 `SDPA → _merge_heads → out_proj → resid_dropout`；Block 原两次 residual 加法未动。weight 在三层均 `[1536,1536]`、stride `[1536,1]`、连续 FP32 cuda:0，bias=None。真实 input/output 是 `[B,T,1536]`，prefill M=B*T，decode M=B。没有将 fc_out 的 solution 或结论移用于本实验。

|负载|阶段|SDPA 输出 shape / stride|merge 输出 stride|共享 storage|
|---|---|---|---|---|
|load1_b1_l32_g256|prefill|[1, 16, 32, 96] / [49152, 3072, 96, 1]|[49152, 1536, 1]|False|
|load1_b1_l32_g256|decode|[1, 16, 1, 96] / [1536, 96, 96, 1]|[1536, 1536, 1]|True|
|load2_b8_l32_g256|prefill|[8, 16, 32, 96] / [49152, 3072, 96, 1]|[49152, 1536, 1]|False|
|load2_b8_l32_g256|decode|[8, 16, 1, 96] / [1536, 96, 96, 1]|[1536, 1536, 1]|True|
|load3_b4_l32_g512|prefill|[4, 16, 32, 96] / [49152, 3072, 96, 1]|[49152, 1536, 1]|False|
|load3_b4_l32_g512|decode|[4, 16, 1, 96] / [1536, 96, 96, 1]|[1536, 1536, 1]|True|
|load4_b4_l512_g64|prefill|[4, 16, 512, 96] / [786432, 49152, 96, 1]|[786432, 1536, 1]|False|
|load4_b4_l512_g64|decode|[4, 16, 1, 96] / [1536, 96, 96, 1]|[1536, 1536, 1]|True|

三层记录相同。12 个 prefill scope 均见 `permute → contiguous → clone → empty_like/empty → copy_ → view`，不同 storage；12 个 decode scope 均无 clone/copy_，共享 storage，无 merge GPU kernel 或正向 allocator 事件。decode 只有 permute/as_strided/view 等 CPU 元数据开销；**在本轮首 decode 布局复制问题上 NO ISSUE**，不是声称 CPU 元数据零成本，也不外推所有 cache 长度。

24 个 out_proj scope 均未见隐式 clone/copy_；reshape 下接 view，weight transpose 是视图。prefill merge 有单独 direct-copy device kernel，不是 hipMemcpy；Linear 自身有输出 allocator 事件，prefill merge 另有整理输出 allocator 事件。观察到的事件不等于每次都调用 hipMalloc，也不能据此排除库预分配 workspace。精确 Bytes 和事件保存在 audit.json。

## 分层原始计时摘要（μs）

每行来自一层/一个真实 shape；host/wall/event 为该行 12 对 Default/Default 共 24 个样本的中位数。M/L 表示 merge/Linear；GPU 栏为独立 Trace 的 kernel duration 总和，是单次带 Profiler/logging 的观察，不是稳定性能均值。

|负载/阶段/层|M|merge host / wall / event|Linear host / wall / event|Trace merge GPU / Linear GPU|
|---|---:|---|---|---|
|load1_b1_l32_g256 / prefill / 0|32|42.01 / 77.14 / 66.56|54.05 / 91.19 / 80.64|5.44 / 34.72|
|load1_b1_l32_g256 / prefill / 13|32|42.51 / 77.50 / 67.04|54.12 / 91.25 / 80.80|5.28 / 33.92|
|load1_b1_l32_g256 / prefill / 26|32|42.36 / 76.71 / 66.08|53.78 / 91.13 / 80.48|5.60 / 33.76|
|load1_b1_l32_g256 / decode / 0|1|16.06 / 46.35 / 36.00|55.94 / 87.75 / 77.12|0.00 / 20.96|
|load1_b1_l32_g256 / decode / 13|1|16.01 / 45.93 / 35.52|55.88 / 87.35 / 76.72|0.00 / 21.92|
|load1_b1_l32_g256 / decode / 26|1|15.89 / 45.12 / 34.88|55.78 / 87.16 / 76.64|0.00 / 20.64|
|load2_b8_l32_g256 / prefill / 0|256|41.91 / 77.03 / 66.48|54.35 / 118.91 / 108.40|11.20 / 80.96|
|load2_b8_l32_g256 / prefill / 13|256|42.26 / 77.06 / 66.48|53.94 / 121.47 / 110.80|10.24 / 67.84|
|load2_b8_l32_g256 / prefill / 26|256|41.80 / 76.09 / 65.76|53.19 / 118.92 / 108.24|10.40 / 125.12|
|load2_b8_l32_g256 / decode / 0|8|15.89 / 45.31 / 34.72|52.39 / 85.87 / 75.28|0.00 / 32.00|
|load2_b8_l32_g256 / decode / 13|8|15.84 / 45.19 / 34.72|52.08 / 85.95 / 75.20|0.00 / 30.56|
|load2_b8_l32_g256 / decode / 26|8|15.98 / 45.52 / 35.04|51.89 / 85.59 / 75.04|0.00 / 29.44|
|load3_b4_l32_g512 / prefill / 0|128|42.14 / 76.91 / 66.32|54.14 / 104.12 / 93.36|5.44 / 88.32|
|load3_b4_l32_g512 / prefill / 13|128|41.80 / 76.09 / 65.52|53.89 / 103.77 / 93.12|7.36 / 71.52|
|load3_b4_l32_g512 / prefill / 26|128|42.21 / 76.47 / 65.68|53.50 / 103.28 / 92.64|7.20 / 176.64|
|load3_b4_l32_g512 / decode / 0|4|16.09 / 45.73 / 35.20|56.43 / 87.73 / 77.04|0.00 / 23.04|
|load3_b4_l32_g512 / decode / 13|4|15.96 / 45.30 / 34.72|55.25 / 86.68 / 76.16|0.00 / 24.16|
|load3_b4_l32_g512 / decode / 26|4|15.79 / 44.85 / 34.72|56.10 / 87.21 / 76.72|0.00 / 23.04|
|load4_b4_l512_g64 / prefill / 0|2048|45.35 / 91.81 / 81.12|56.09 / 319.91 / 294.00|51.52 / 269.92|
|load4_b4_l512_g64 / prefill / 13|2048|44.27 / 90.86 / 80.24|55.14 / 320.31 / 295.12|51.36 / 268.96|
|load4_b4_l512_g64 / prefill / 26|2048|44.89 / 91.50 / 80.96|55.25 / 319.40 / 293.12|51.68 / 269.44|
|load4_b4_l512_g64 / decode / 0|4|15.76 / 45.11 / 34.96|54.94 / 86.57 / 75.68|0.00 / 23.04|
|load4_b4_l512_g64 / decode / 13|4|16.00 / 45.38 / 35.04|55.30 / 86.72 / 76.16|0.00 / 22.72|
|load4_b4_l512_g64 / decode / 26|4|16.05 / 45.70 / 35.36|55.45 / 86.96 / 76.48|0.00 / 23.36|

**计时限制**：decode merge 无 GPU kernel，但 event 仍约 35 μs，直接证明 event 跨度包含 host 提交气泡，不能解释为 GPU merge 时间。Linear event 约 75–77 μs 也不能冒充其约 20–30 μs 的 kernel 净时间。host_call 包含 Python/ATen/allocator/submission，不是纯 HIP enqueue；wall 包含同步返回。per-call sync、事件记录/初始化及 Default/Default 顺序都会影响采样环境，不能直接外推常规模型吞吐。

原始成对样本全保留，未据 Default/Default 估计任何候选增益或 CI。真实模型 Trace 里的 prefill GEMM 与孤立 Trace 有明显差异（例如 B8 的约 123–282 μs 与孤立约 68–125 μs），进一步禁止用单次 Profiler 排名或拼接端到端收益。

## Correlation 与 kernel/rocBLAS inventory

28 份 Trace 分别处理 frontend CPU op 的 External id 域，再以 kernel correlation 对应唯一 runtime launch，并验证 launch External id 与 CPU op 一致；不把 GPU annotation 当 kernel，也不按 GPU 时间邻近挑模块。24 份 isolated Trace 的全部 45 个 kernel 都唯一归属：12 个 merge copy + 33 个 Linear kernel。真实模型四份 Trace 中同样取得 48 个目标 scope。

- M=1：`Cijk_S` + `MT32x16x16 ... GSU4 ...` GEMM，两 kernel。
- M=4：同类两 kernel。M=8：`MT32x16x32 ... GSU1 ...`，单 kernel。
- prefill M=32/128/256/2048 的完整 kernel 名、逐 kernel 时长和对应 CPU op/launch ID 均在 audit.json；不能从名字推断 rocBLAS solution index。
- rocBLAS trace 筛得 456 次 Attention-compatible shape 的 `rocblas_sgemm`，数学维 M∈{1,4,8,32,128,256,2048}, N=K=1536。column-major 日志为 `T,N,m=1536,n=M,k=1536,alpha=1,beta=0,lda=ldb=ldc=1536,atomics_allowed`；原始指针与日志行号完整保留。
- 无 bias add/epilogue。`rocblas-bench` 不在 PATH、nm 可用；支持 solution index 集合 **尚未枚举**。kernel inventory 不是 solution inventory。

## 数值与短窗口

72 次 Default 重复观察全部 finite；36 次 prefill 均报告逐位相同。decode 的 M=8 九次逐位相同；M=1/4 共 27 次均不逐位相同。27 份保存的 reference/observed 在 CPU 独立复算 differing elements、max abs/rel 与服务器报告完全一致。

|decode 负载|不位同次数/9|最大 differing elements|最大 abs|最大 rel|
|---|---:|---:|---:|---:|
|B1/L32|9|397|9.5367431640625e-7|7.984031981322914e-5|
|B8/L32|0|0|0|0|
|B4/L32|9|1856|3.814697265625e-6|4.200357070658356e-4|
|B4/L512|9|1620|4.76837158203125e-7|3.6420584365259856e-5|

未保存差异的 45 组只有服务器零差异记录，不能声称本地独立重算了它们的完整输出。M=1/4 的漂移与其 GSU4/atomics_allowed 路径同时出现，**不是对原因的独立证明**；未修改 atomics 或任何 math flag。

四负载 Default 的前两个生成 token 与公开参考全部一致（34/34）；这些 token 来自 capture 生成，不能证明后来隔离重复中的 out_proj 漂移不影响 logits/token。没有将漂移输出回注模型，没有记录候选 logits/token，也没有候选短窗口 A/B。不能擅自定义新容差。

## 决定与下一阶段

1. decode layout 整理方向停止：本窗口 **NO ISSUE**，不改 layout。prefill 有约 4–44 μs 真实模型 copy kernel（孤立约 5–52 μs），只保留独立观察，不为消除此复制而修改 SDPA 或数学顺序。
2. out_proj Default 尚无“已最优”证据；M=1/4 的约 20–26 μs 两 kernel 有受限 P0 研究预算，但 Python host 约 55 μs，wrapper 很可能需要特别控制，尚无净收益证据。
3. 下一步仅运行 `inventory.py` 取得目标 native 库符号/头文件/API 能力；不初始化 GPU、不做 GEMM、不调优。确认 ABI 与支持 shape API 后，才制定小规模 enumeration/microbenchmark 预算。
4. Default 的不位同记录完整保留，严格候选 bitwise 门不变；若候选不位同，记录并停在数值门，不能因历史漂移自行豁免。
5. 当前整体 **NEED MORE EVIDENCE**。候选 solution、wrapper 成本、候选 logits/token 和真正 A/B 均待测。未运行 P2/P3/P4，没有修改已有运行时/benchmark/public_test，没有合并 integration/main。
