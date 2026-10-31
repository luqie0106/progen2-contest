# 固定完整B8 Attention操作数：先导复核

原始包SHA256：`8662bba6714c7c00f05c03a4c60053640f4bb74cbacd71163d68519fc9537fc2`。本地从原始pt重算保存统计通过；源码提交 `9bb92429108916a22f7968586fde70609cc2770f`。

选定层：[0, 13, 26]；每路径预热2次、重复10次。B8/L32，生成至第100步，sample_index=4。

共18条层/路径组合；重复输出出现差异的组合数为0，与对应live anchor不同的组合数为0。输入重建后的shape/stride/storage_offset/dtype字段不一致数为0。

## 逐路径结果

pipeline同时核对输出与返回的注意力权重；matmul核对完整输出。live anchor是实际采集调用的对应结果，FP32控制的anchor来自控制路径自身。

|层|路径|重复次数|是否有重复差异|是否与live anchor不同|
|---|---|---:|---|---|
|0|pipeline_fp16|10|False|False|
|0|pipeline_fp32_operand_control|10|False|False|
|0|qk_fp16|10|False|False|
|0|av_fp16|10|False|False|
|0|qk_fp32|10|False|False|
|0|av_fp32|10|False|False|
|13|pipeline_fp16|10|False|False|
|13|pipeline_fp32_operand_control|10|False|False|
|13|qk_fp16|10|False|False|
|13|av_fp16|10|False|False|
|13|qk_fp32|10|False|False|
|13|av_fp32|10|False|False|
|26|pipeline_fp16|10|False|False|
|26|pipeline_fp32_operand_control|10|False|False|
|26|qk_fp16|10|False|False|
|26|av_fp16|10|False|False|
|26|qk_fp32|10|False|False|
|26|av_fp32|10|False|False|

## 采集时完整生成

固定FP32 Token历史的采集生成在sample4第100步，原始Logits选择D；E−D=-0.0003509521484375。保存的最终输出仍被强制为参考Token，不能用强制输出当成原始argmax。

## dtype、布局与mask

- 层0（transformer.h.0.attn）：Q/K/V的(shape, stride, dtype)分别为 ([8, 16, 1, 96], [1536, 96, 1536, 1], 'torch.float32'); ([8, 16, 131, 96], [201216, 12576, 96, 1], 'torch.float32'); ([8, 16, 131, 96], [201216, 12576, 96, 1], 'torch.float32')；实际divisor=9.797959327697754；attention_mask=None；head_mask=None；因果mask全部为True：True。
- 层13（transformer.h.13.attn）：Q/K/V的(shape, stride, dtype)分别为 ([8, 16, 1, 96], [1536, 96, 1536, 1], 'torch.float32'); ([8, 16, 131, 96], [201216, 12576, 96, 1], 'torch.float32'); ([8, 16, 131, 96], [201216, 12576, 96, 1], 'torch.float32')；实际divisor=9.797959327697754；attention_mask=None；head_mask=None；因果mask全部为True：True。
- 层26（transformer.h.26.attn）：Q/K/V的(shape, stride, dtype)分别为 ([8, 16, 1, 96], [1536, 96, 1536, 1], 'torch.float32'); ([8, 16, 131, 96], [201216, 12576, 96, 1], 'torch.float32'); ([8, 16, 131, 96], [201216, 12576, 96, 1], 'torch.float32')；实际divisor=9.797959327697754；attention_mask=None；head_mask=None；因果mask全部为True：True。

两次matmul实际记录的操作数dtype集合：{'fp16': ['torch.float16'], 'fp32': ['torch.float32']}。详细shape、stride、storage_offset及指针对齐余数见analysis.json。FP32操作数控制沿用同一组件函数，不是另加载的baseline。

## 结论边界

- 本轮选定层的固定操作数回放未观察到重复输出波动。
- 固定回放的可重复性与完整生成中的E/D变化是不同观测；本轮不能将完整生成的变化直接归因于这些固定输入下的QK或AV调用。
- 仅采样选定层、一个生成位置和一组固定操作数；不能证明全部27层稳定，也不能排除其他输入、分配地址、缓存状态或运行上下文下的变化。指针对256的余数相同仍不代表完整地址或存储别名相同。
- 采集包含Hook、CPU拷贝与同步，回放在采集生成完成后进行；它不证明未观察的原生路径逐位可重复。相同Token历史不保证每次完整生成的Q/K/V或KV数值相同。

## 后续优先项

比较多次固定FP32 Token历史的完整生成，在第100步逐层记录完整B8 Q/K/V以及层输入/输出的跨次差异，寻找变化最早出现的边界；可先保存摘要与候选层完整张量，避免每轮归档所有KV造成大文件。若扩展本工具覆盖全部层，仍需另做跨次输入比较，不能把单组固定操作数回放当作跨生成一致性证明。尚未启动后续DCU实验。

## 重现

```bash
python tools/analyze_fixed_attention.py <本轮解包目录> --archive <fixed-attention-results.tar.gz> --output <报告目录>
```
