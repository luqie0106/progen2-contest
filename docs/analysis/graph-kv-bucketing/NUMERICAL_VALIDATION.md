# 数值验证状态

本轮尚未实现分桶，尚无分桶 Token 一致率。
本地 Torch 2.11.0+cpu、HIP=None、cuda_available=False，不能完成 DCU 验收。

冻结基点的归档 REVIEW.md 记录三组公共 Token 13,824/13,824、正式测量输出138,240/138,240；
这些是历史固定容量 Graph 的证据，不能代替分桶验证。
历史 logits 最大差约 3.05e-5–4.58e-5，Token 一致不代表逐位数值一致。

若第一阶段通过，先完整比较固定容量和分桶的全部 Token ID 和字符串，再允许性能筛选。
必须保存双方实际输出、逐位置比较结果和首个差异；任何差异立即停止。
改变 SDPA 长度可能改变 FP32 GEMM/softmax 归约，不能靠尾部 mask 推导数值必然相同。
覆盖 S-1/S/S+1 边界、同形状不同内容 A/B/A、无外部 reset、B1/B8/B1；
检查54个 KV 指针、position、counter、visible、最后 logits，以及两图最后输出的正确选择。
全部生成步骤按自回归依赖顺序执行。
