# 当前 Graph 真实组成

完整逐项表、调用位置、关闭方式与伴随变化见 [STATIC_AUDIT.md](STATIC_AUDIT.md)。该表为先行提交 `29d492a`，不是事后根据性能结果修改的解释。

冻结基点：`integration/fp32-optimized@e594d9d84a5ae4e79c0eb0bb8d5f8021b462778f`。实际入口 `full_step_graph/solution.py`。已核查 docs/SUBMISSION.md、INTERFACE.md、BASELINE.md、full_step_graph/README.md、solution.py、kernel.py 及其安装链。

构造链：full_step_graph → mlp_block_dispatch → qk_joint_rope → qkv_fp32_optimized → attention_rope_layout → rope_fp32_fused_mlp → rope_fp32_fused。安装链仅说明如何构造；Decode 是否启用由 `_step` 的直接调用进一步确认。

Decode 每步：embedding → 27 次 [LN → grouped QKV → device-position joint RoPE → 静态 KV 写入 → fixed-capacity math SDPA → out_proj → native fc_in → custom GELU → native fc_out → 顺序两 Add] → LN/head → 20 字母 greedy → 输出/input/position/counter 写入。

ACTIVE：expanded 表读取、joint QK、grouped 权重与 split、54 个冻结 native plan、custom GELU、math SDPA、原生 LN/Add、设备计数与静态 Decode KV。
PARTIALLY_ACTIVE：静态 KV 的思路已纳入 Decode，但不是直接运行历史 kv_static_model；Prefill 保留模型动态 KV。
INACTIVE：torch.compile、低精度、FP32 FlashAttention、Residual+LN 融合、历史 Python phase routing wrapper。
UNCERTAIN：新候选最终实际 Kernel 名称/launch 数、Graph 内特性独立收益、复制实际成本及硬件根因；没有本轮设备采集支持这些结论。

历史 Graph 的 B1/B8 均值约 1.915/2.395s；合并前两会话约 1.951/2.375s 和 1.953/2.399s。它们来自不同冻结轮次，不能混作本轮 control，也不能从差值断言 B8 负优化。相对什么 baseline 的“约4×”未在本轮建立同轮原始对照，因此不作为接受结论。

原 Graph 的 CPU 离线重算结果保存为 ANCHOR_OFFLINE_REVIEW.json；它支持既有归档可复算，不代表新候选已通过。后续 integration 合并回归被用户明确免除，是 NOT_RUN，不能改写成设备 PASS。


本轮新增真实设备证据已回传：见REVIEW_20261102.md。当前ACTIVE安装与直接Decode调用路径的源码身份、捕获/回放、公共Token及生命周期已核对；五项关闭与独立双Add数值门通过。各项Graph边际收益仍只有screen，统一标INCONCLUSIVE，未做ABBA或Kernel级归因。
