# Grouped QKV projection（模型级方案 B）

**状态**：实验分支，未合入 `main` / `integration`。
**依据**：`docs/analysis/sdpa-qkv-contiguity/REVIEW.md` §6.5、§7.5。

## 做了什么

上游 `ProGenAttention` 的融合投影输出是 8 组交错的 `[q(192) v(192) k(192)]`。按 q/v/k 切开后，
组与组之间隔着 576 的距离，`_split_heads` 的两次 reshape 无法成为视图，必然复制一次——
每次调用 3 份（q/v/k），8 token 窗口 648 次。

本目录在**加载后**做两件事：

1. 按 `group_perm` 重排 `qkv_proj.weight` 的行，使投影输出变成 `[q(1536) v(1536) k(1536)]`；
2. 用 `MethodType` 替换该层的 `forward`，把 `split` 与 head 合并换成视图。

其余全部保持上游：同一个 `Linear`、同一段 RoPE、同一次 KV `cat`、同一个 `_attn`、同一个 `_merge_heads`。

## 运行

```bash
# 对照：不安装任何东西，必须与 FP32 基线完全一致
PROGEN_QKV_GROUPED=0 python -u tools/benchmark_inference.py \
  --submission qkv_grouped --load load2_b8_l32_g256 --warmup 1 --repeat 1 \
  --output-root /tmp/qkv-ctl

# 候选
PROGEN_QKV_GROUPED=1 python -u tools/benchmark_inference.py \
  --submission qkv_grouped --load load2_b8_l32_g256 --warmup 1 --repeat 1 \
  --output-root /tmp/qkv-grp
```

## 判据

| 步骤 | 判据 |
|---|---|
| `check_qkv_grouped.py`（CPU） | 置换可逆、head 合并是视图、整段与增量 decode 的 logits 与基线逐位一致 |
| 对照跑 `PROGEN_QKV_GROUPED=0` | 一致率必须 100%；否则是包装层引入了差异，候选结果不可用 |
| 候选跑 | **Token 一致率**，不是逐位一致——decode 的 fp32 投影会差约 2.9e-04（REVIEW §7.5） |

## 预期与风险

- 微基准：Attention 段 decode −6.7%（Event）/ −6.6%（host），复制 12→9 次/调用；**端到端占比未知**。
- 数值：置换改变小 M GEMM 的归约顺序，logits 会有 1e-4 量级漂移；是否影响 Token 尚未测。
- 若候选一致率低于 100%，按 REVIEW §8 关闭该方案，不做容差放宽。
