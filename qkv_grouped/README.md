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

## 实测结果（2026-10-31，gfx936，`warmup=2 repeat=3`）

| 负载 | 对照（baseline） | 方案 B | 变化 | 一致率 |
|---|---|---|---|---|
| load1_b1_l32_g256 | 9.643 s | 8.921 s | −7.5% | 100% |
| load2_b8_l32_g256 | 9.554 s | 8.955 s | −6.3% | 100% |
| load3_b4_l32_g512 | 19.286 s | 18.000 s | −6.7% | 100% |
| load4_b4_l512_g64 | 2.538 s | 2.369 s | −6.7% | 100% |

- 四负载 **Token 一致率全部 100%**：微基准里 decode 投影的 2.9e-04 漂移没有翻出 token。
- 端到端快 **6.3%~7.5%**，四负载方向一致。
- 收益机制仍未测（REVIEW §7.5），本实现只做「消除复制」，不做调度/融合类优化。

## 待办

- 机制：同 pass 的 gap 测量（可选，不影响验收）。
- 集成：经 lcr 认可后合入 `integration/fp32-optimized`，并把 `solution.py` 的开关固化（默认开启、保留 `=0` 对照）。
