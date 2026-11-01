# 严格 FP32 数值风险

## 四种验收不可混淆

数学等价不约束舍入。allclose只约束指定容差，不能保证bitwise；逐位相同应以FP32位模式比较（包含符号零/NaN位模式），不是仅torch.equal。局部bitwise也不能代替完整生成Token一致；反之Token一致不代表中间Tensor一致。全部四项需分别记录，不能以默认allclose作为通过标准。

## 两次 Add

原式为 t=RN32(a+m)，y=RN32(t+x)，每次由独立float Kernel物化结果。不能改成 a+(m+x)，也不能利用更宽寄存器跨过t的FP32舍入。正常有限值的FP32加法按预期舍入，但目标设备的FTZ/denormal、溢出、NaN行为及编译器设置仍需验证，不能凭源码声称所有bit模式一致。两次纯加法无乘法，本身不是FMA问题；危险在重结合。最小候选必须明确FP32输入、FP32临时值，禁止fast-math重排。

## LayerNorm

目标语义是对每行最后1536元素做均值与总体方差，epsilon=1e-5，随后normalize、gamma、beta，输入/参数/输出FP32。数学表达式 `(x-mean)/sqrt(var+eps)*gamma+beta` 不能确定实际浮点执行顺序。

当前 Kernel 名已确认 vectorized_layer_norm_kernel<float,float>。离线材料没有该海光 PyTorch build 对应的完整ATen Kernel源码/编译参数/反汇编，因此实际Welford或分段归约的实现、shuffle顺序、warp宽度、向量化、rsqrt近似、affine是否FMA均标记 **Unknown**。不把上游通用PyTorch实现当成目标build已验证语义。

Triton的sum(x)/N、sum(x*x)/N-mean*mean、两遍中心方差、Welford等彼此不保证逐位相同，尤其1536常被mask/pad到2048，归约树与原向量化实现可能不同。variance+epsilon的位置、rsqrt与sqrt/div选择、invstd先乘gamma或先乘中心值、最后加beta是否FMA均会改变舍入。用更高精度统计同样不能保证比赛参考一致。

跨层融合还需保留y=RN32(t+x)后再参与LN统计，不能把未舍入的和送入归约。gamma/beta可能随层不同，不能沿用初始化1/0；每层真实权重必须读取。

不同B/S、指针对齐、stride、storage_offset可能改变原Kernel选择或内部路径。当前B1/B8短窗口观察到同一Kernel名称，不证明所有形状同一归约树。独立LN需记录输出布局、均值/rstd（如可见）、最大绝对/相对误差、ULP、非有限值及不等元素数。

## 历史经验的证据边界

集成已有四负载完整Token通过记录，只覆盖旧实现。用户提到FP32 FlashAttention失败，但本轮已读取的同身份集成证据中没有可核验的该失败原包，故不引用其具体误差或归因，不将其他attention/低精度实验冒充Flash证据。共同风险推论是更换归约顺序可能改变logits，靠近top1/top2边界时Token会翻转；后续层和自回归反馈会放大差异。这个推论不是对特定失败记录的因果证明。

若候选局部不逐位相同，必须停下定位，不能以四负载偶然Token通过就声称数值安全。最终仍必须在未强制参考Token的正常生成路径验收全部公开负载，固定Token历史仅作分歧定位。
