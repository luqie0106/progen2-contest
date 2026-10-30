# FP32 MLP 五轮结果复核

## 结论

custom-gelu 两轮全部配对耗时下降，支持保留候选；收益幅度受进程间状态变化影响。compile-gelu 和 compile-mlp 各自同轮对照全部回退，当前配置不采用。没有将跨轮绝对耗时直接比较，也没有从计时中扣除编译成本。

## 证据核对

归档 SHA-256：`b05fb79459fbed1c10cfba9a8a224ed42d809ee613a8d35463f50fa7db0c3734`。

五轮同提交 3559e68、Torch 2.4.1、HIP 6.1.25065、BW；源码状态仅未跟踪 checkpoints。20个开发Benchmark进程、400次开发计时测量，全部 same=total，累计460800个被比较字符位置。此计数不是独立样本量。

完整四负载的精度诊断摘要及双方 FP32 参数元数据通过。逐测量结果配置、负载、3次预热/5次测量、提交及保存的summary重算一致。两个Compile候选的80次开发计时测量，编译记录可用且新增后端回调、重编译和graph break均为0。

归档按要求排除了原始 logits capture 和 topk_comparison，因此本地不能重新从原始 logits 构建精度报告；这里只核对保存的精度摘要和正式字符一致率。未验证模型权重文件哈希、设备频率/温度、无其他负载或公式逐位一致。

## 各轮对照

负值为耗时降低。中点比值=(B1均值+B2均值)/(A1均值+A2均值)-1，仅为描述性汇总，不是显著性或漂移校正。保留两次配对，不将进程内5次重复当作5个独立进程。

|轮次|负载|配对1 %|配对2 %|中点比值 %|A2相对A1 %|
|---|---|---:|---:|---:|---:|
|mlp-fp32.compile-gelu.gRSqh9|load1_b1_l32_g256|1.773|1.557|1.666|-0.746|
|mlp-fp32.compile-gelu.gRSqh9|load2_b8_l32_g256|2.864|1.962|2.415|-0.749|
|mlp-fp32.compile-gelu.gRSqh9|load3_b4_l32_g512|2.864|1.863|2.365|-0.690|
|mlp-fp32.compile-gelu.gRSqh9|load4_b4_l512_g64|1.801|1.353|1.578|-0.656|
|mlp-fp32.compile-mlp.ptzpVf|load1_b1_l32_g256|1.704|0.858|1.279|0.831|
|mlp-fp32.compile-mlp.ptzpVf|load2_b8_l32_g256|4.476|3.004|3.740|-0.001|
|mlp-fp32.compile-mlp.ptzpVf|load3_b4_l32_g512|4.150|3.229|3.690|-0.181|
|mlp-fp32.compile-mlp.ptzpVf|load4_b4_l512_g64|2.745|1.560|2.153|0.136|
|mlp-fp32.custom-gelu.bYnHyn|load1_b1_l32_g256|-1.770|-1.804|-1.787|-0.442|
|mlp-fp32.custom-gelu.bYnHyn|load2_b8_l32_g256|-1.150|-1.611|-1.380|0.303|
|mlp-fp32.custom-gelu.bYnHyn|load3_b4_l32_g512|-1.435|-1.849|-1.641|-0.559|
|mlp-fp32.custom-gelu.bYnHyn|load4_b4_l512_g64|-2.188|-2.514|-2.351|-0.529|
|mlp-fp32.custom-gelu.gM7U83|load1_b1_l32_g256|-3.318|-0.488|-1.913|-1.378|
|mlp-fp32.custom-gelu.gM7U83|load2_b8_l32_g256|-3.446|-1.422|-2.441|-1.435|
|mlp-fp32.custom-gelu.gM7U83|load3_b4_l32_g512|-3.245|-0.394|-1.829|-1.299|
|mlp-fp32.custom-gelu.gM7U83|load4_b4_l512_g64|-4.819|-1.033|-2.939|-1.380|
|mlp-fp32.eager.Us3jYX|load1_b1_l32_g256|1.288|-0.060|0.610|1.111|
|mlp-fp32.eager.Us3jYX|load2_b8_l32_g256|1.190|-1.206|-0.015|1.118|
|mlp-fp32.eager.Us3jYX|load3_b4_l32_g512|0.984|0.161|0.571|0.800|
|mlp-fp32.eager.Us3jYX|load4_b4_l512_g64|0.743|0.213|0.477|0.872|

## 解释

Eager自对照配对波动为-1.206%至+1.288%，不是固定噪声阈值。第二轮custom-gelu的A2比A1更快、B2比B1更慢，显示非恒定进程状态；ABBA不能保证消除非线性漂移。两轮四负载全部配对方向一致是有用证据，但不能把最大4.819%称为稳定收益，也不足以给统计显著性。

本轮结果没有直接分离Linear、GELU和CPU包装的贡献。此前td9gKR只覆盖original/compile-mlp；不能替代custom-gelu或compile-gelu的设备时间线。Compile稳定阶段没有新增编译，回退原因不能归为测量期间持续重编译；guard/调度、kernel实现等仍是假设。

## 下一步

保持现有实现和原始成绩。优先为custom-gelu补B1→B8短Profile，与同提交Eager配对，验证kernel减少与提交间隔；保持真实关联证据边界，不能按名称或相邻时间猜模块。该Profile仅用于解释，不再把它作为正式性能测量。之后再决定Linear bias/GELU epilogue或SDPA组合；不要在尚未定位前同时改变算法、编译参数和精度。

未修改实验代码、分支、服务器文件，未提交或推送。


本报告记录3次预热/5次测量的开发Benchmark，不能替代run_recorded_test.sh每负载1次预热/1次计时的正式记录。正式入口结果待DCU执行后另行归档。
