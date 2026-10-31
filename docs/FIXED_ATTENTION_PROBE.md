# 固定完整B8操作数的Attention重复检查

工具 `tools/probe_fixed_attention.py` 是下一步诊断，尚无DCU运行结果。默认选择Attention索引0、13、26做先导检查，索引按named_modules中真实ProGenAttention顺序列出并保存模块路径；不是只截取sample4，也不代表已检查全部27层。其他层可通过 `--layers` 指定。

复用明确的上一轮参考文件，在attention FP16候选中按FP32 Token历史生成到第100步，保存选定层的完整B8 Q/K/V、attention_mask、head_mask、因果mask切片、masked_bias与实际scale/divisor。还观察原 `_attn` 实际执行的两次torch.matmul，捕获转换/转置之后的完整操作数。不会修改baseline、组件实现或计时框架。

每个张量保存值、dtype、shape、stride、storage_offset及指针对256的余数。回放重建原stride与storage_offset，保留全部B8；不保证原分配地址、跨张量存储别名或缓存状态相同。新分配地址的余数另存，不能把重建张量当作地址完全相同的原始张量。带内部重叠、无法copy的视图会失败，不静默转连续布局。

所有选定层先完成采集和整次生成，再执行回放；不会把重复回放插入到后续层计算之前。采集本身包含CPU拷贝/同步及临时torch.matmul观察包装，会改变执行时序，不声称与未观察的原生运行完全等价。包装仅供单线程独立诊断进程使用，异常时恢复原调用。

## 六种回放

- `pipeline_fp16`：固定入口Q/K/V和mask，调用原attention FP16 `_attn`，保存输出及返回的注意力权重。
- `pipeline_fp32_operand_control`：用相同入口与同一 `_attn` 函数，将其 `_dtype` 参数设为FP32。这是同一组件函数的操作数对照，不是另加载的FP32 baseline，也不保证内部cast后的布局与FP16完全相同。
- `qk_fp16`、`av_fp16`：分别固定实际QK与AV调用的操作数，重复原torch.matmul。固定AV输入意味着不再包含上游QK/softmax的变化。
- `qk_fp32`、`av_fp32`：固定FP32操作数控制路径实际使用的两次matmul输入并重复；跨dtype路径的数值/布局可能不同，只比较各路径内部的重复波动。

记录每次完整输出，从保存值重算相对于第一次的差异次数和最大绝对误差。次数不含“与自身不同”的第一轮；重复次数包含第一轮。这里测的是可重复性，不是FP16对FP32的精度误差或性能。

## 服务器步骤

先确认DCU空闲且工作树无本地改动：

```bash
cd /root/progen2-precision-review
git status --short --branch
git fetch origin codex/low-precision-review
git switch --detach origin/codex/low-precision-review
git rev-parse --short HEAD
ls -lh tools/probe_fixed_attention.py tools/check_fixed_attention.py
python tools/check_precision_point_report.py
python tools/check_fixed_attention.py

# 以下占用DCU；先导检查选3层，所有层仍保留完整B8
python -u tools/probe_fixed_attention.py \
  --source-run /root/run/precision-point-repeats/20261031T074327Z-detached-5z8rlx8k \
  --layers 0 13 26 --repeats 10 --warmup 2 \
  --output-root /root/run/fixed-attention
```

使用本轮实际打印的目录离线重算：

```bash
python tools/probe_fixed_attention.py --check /填写本轮实际目录
```

会保留完整操作数与输出，结果体积可能达数百MB，取回时应打包整个本轮目录。检查验证参考hash、强制Token历史、完整batch、重复次数及保存输出统计；它不在CPU重演DCU算子。

## 解读边界

固定QK或AV输入仍有变化，说明该独立调用在本轮条件下不逐位可重复；不能据此命名内核、split-K或归因硬件。整段Attention有变化而两个独立matmul不变，仍需检查输入分配、softmax、中间结果和上下文差异，不能直接认定softmax是根因。3层均不变不能排除其他层或原生成路径中的变化；下一步可扩展层覆盖，或对照无历史KV复用的固定前缀重算。当前工具不实现无KV重算，也不寻找“第一个有误差的层”。
