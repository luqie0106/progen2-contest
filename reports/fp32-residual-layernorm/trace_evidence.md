# 已有 Trace 证据

仅使用 Baseline 内 `reports/fp32-current-evidence` 的 batch.8ByxOJ 原包、summary.json 及 profile-B1/B8-launches.json。原包 SHA256 `ead39ce86e9b8acbf73b5c4dcc14a33160484e6ad91d8e443084e07af0eb0f75`，本轮脚本重新计算。运行 SHA `11e27f85bf3e64202c0e3772bf19571eae762a28`；Torch 2.4.1、HIP 6.1.25065、BW，构建配置另报 HIP Runtime 6.1.25085，不能抹去该区别。gfx936 为任务环境描述，本轮没有独立查询硬件。

summary 身份记录与 `reports/fp32_integration_current_state.md` 相符；历史审查报告已核验 tracked 源码哈希，本轮未重验服务器模型权重。当前相关运行源码与运行提交无差异。旧 short.MAyMLL、GELU/MLP 对照、其他优化版本不能拼成当前集成 Trace。

## ATen → Runtime → GPU

原始 Chrome Trace 的 category 名称仍是 cuda_runtime（HIP 后端）；不可因名称误称 CUDA 硬件。离线脚本将已归属 launch 表的 correlation 与原始 kernel 事件匹配，不按 ATen 次数估算 Kernel。

- LN: aten::layer_norm → aten::native_layer_norm → hipLaunchKernel → `vectorized_layer_norm_kernel<float,float>`。
- Block 两次 Add: aten::add → hipLaunchKernel → `vectorized_elementwise_kernel<4, CUDAFunctor_add<float>, ...>`。

下表单位均为 us，窗口是 **8 个生成步骤，包含 prefill**。不是纯 decode，也不是 B8 的64个输出位置。

|batch|LN launch/kernel|LN GPU累计|LN Runtime API wall|Add launch/kernel|Add GPU累计|Add Runtime API wall|
|---|---:|---:|---:|---:|---:|---:|
|1|224/224|1596.320|2085.176|432/432|1707.040|2443.814|
|8|224/224|1843.040|2005.475|432/432|1164.639|2286.698|

每生成步骤窗口均值：LN 28个、Add 54个；B1 GPU LN=199.540、Add=213.380；B8 LN=230.380、Add=145.580。源码预期纯 decode 同样28 LN/54 Add，但纯 decode 的 GPU/host 时间 **Unknown**，不能用上述均值冒充。Runtime API wall 是提交函数自身时长，不包含所有 Python/dispatcher 成本，也不是可直接节省的延迟。

模块归属为 partial：旧汇总 LayerNorm GPU/step B1=188.560、B8=223.240；Block Add=199.760/137.600，与原始 correlation 汇总不同。不得把部分覆盖归属和全 Kernel 关联混算或补零。原始 Kernel 名和计数作为实际执行证据；模块路径数字只作 partial 辅助。详见 evidence_analysis.json。

## 空闲、分配与关键路径

B1 窗口405656.007 us、设备 busy并集53282.274 us；B8为402017.247/72834.642 us。空闲存在，但无显式 prefill/decode 标记，不能称为 decode bubbles。当前离线脚本没有逐条证明最终 residual Add 到下一 LN 之间的间隙归因，该边界可消除空闲时长 Unknown。不能把总体 idle 全归到 LN。

源 Add 产生 t/y 两个逻辑 Tensor，t 仅供第二次 Add 消费，故有消除物化的静态依据。Trace 有 aten::empty（LN 汇总672次），但没有本轮可验证的分配地址和内存流量，不能声称全部 empty 都可消除或属于输出 y。mean/rstd 输出和缓存分配也需区分。y 仍供下层 residual 使用，必须保留。

LN/Add 是前向依赖链上的必要结果；它们对完整生成延迟的贡献和可消除比例没有通过反事实实验测定。GPU累计+CPU时长+idle不能相加为真实收益。Profile 本身明显扰动执行，不能把短窗口时间比例直接套正式 Benchmark。

## 负载覆盖

|负载|同身份正式Benchmark B均值 s|局部 Trace|可用融合时间上界|
|---|---:|---|---|
|B1/P32/G256|5.891117|仅8步骤，含prefill|Unknown|
|B8/P32/G256|5.929160|仅8步骤，含prefill|Unknown|
|B4/P32/G512|11.910632|无|Unknown|
|B4/P512/G64|1.512332|无|Unknown|

四负载原路径均通过历史公开参考 Token 检查，但没有任何候选融合的结果。不能外推后续长 KV 或其他负载性能。
