# 实际前向依赖图

以下行号均属于 Baseline `8a0d526b5f7ce49a30736d05c841aee093e30c01`，可用 `git show <SHA>:<path>` 查看，不能用当前工作分支文件行号代替。

```mermaid
flowchart TD
 X[Block i 输入 x] --> LN[ln_1 x]
 X --> A2[第二次 Add]
 LN --> AT[Attention: QKV / RoPE / Math SDPA]
 LN --> MI[MLP fc_in]
 AT --> OH[merge heads / out_proj / dropout]
 MI --> GE[custom GELU]
 GE --> MO[fc_out / dropout]
 OH --> A1[第一次 Add: t = a + m]
 MO --> A1
 A1 --> A2
 A2 --> Y[y = t + x]
 Y --> NL[下一 Block ln_1 或最终 ln_f]
 Y --> R[下一 Block residual 分支]
 NL --> BOTH[下一层 Attention 和 MLP]
```

`progen2/models/progen/modeling_progen.py:248` 定义 ln_1；261 保存 residual（同一个 Tensor 引用），262 执行 LN；263–274 两个分支共享 LN 输出；275 的 Python 左结合表达式执行 `t=a+m; y=t+x`，不是串行 Attention residual → LN → MLP。MLP 的 230–240 为 fc_in → activation → fc_out → dropout。Attention 的 213–216 为 merge_heads（含布局处理）→ out_proj → resid_dropout，随后才返回 Block。模型循环 501–510 取 Block 输出，523 执行 ln_f；474–475 在请求 hidden states 时还保留层输入。

config `progen2/checkpoints/progen2-medium/config.json` 明确 hidden=1536、27层、16 heads、epsilon=1e-5、FP32、dropout=0。baseline/solution.py:56–63 加载 FP32 并 eval，因而本路径 dropout 为 identity。不能将训练 dropout 融入推理结论。

当前实际入口是 qkv_fp32_optimized/solution.py，不是仍为骨架的 submission/solution.py。它继承 rope_fp32_fused_mlp；后者只替换 MLP activation。qkv_fp32_optimized/core.py 仅修改 QKV 拆分及权重行排列；attention_rope_layout/core.py:57–90 改 RoPE 部分；rope_sdpa/solution.py:23–28 安装 _attn 包装。均不改 Block Add 或 LN。

## 消费者、别名和布局

x 与 residual 共享引用；z 被 Attention/MLP 共享；y 在下层被 LN 与 residual 双消费者使用。因此跨层融合必须返回 y 和 normalized y，不能只保留归一化结果。末层 ln_f 在关闭 hidden states 时可能不需保留 y，但须单独限定接口。禁止原地覆盖 x/z/a/m；这些张量可能被 Hook、hidden states 或异步消费者持有。返回 tuple 中 cache 是 K/V 分支，不是 y 的别名证据。

源 Add 是 out-of-place；Trace 看到的 Attention aten::add_ 不能归于 residual。没有发现本路径 Block 的原地 Add。

Prefill 预期 [B,P,1536]，decode [B,1,1536]。连续布局预期 stride=(P*1536,1536,1) 与 (1536,1536,1)，形状和 stride 不相同；维度为1时 stride 可有多种等价表示。原 Trace 未记录真实 LN 输入 strides/storage_offset，故实际值 Unknown。不得从 Q/K/V 的 stride 推断 residual stride。独立 LN 应沿最后1536元素归约，输出必须供 Linear 和 residual 正确使用；非连续/偏移输入须验证或回退，不能默默复制并把复制成本排除。
