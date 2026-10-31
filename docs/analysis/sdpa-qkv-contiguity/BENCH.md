# QKV 布局微基准：运行与判读

**脚本**：`tools/bench_qkv_layout.py`
**目的**：在 gfx936 上回答 REVIEW §8 的剩余问题——消除 648 次 `_split_heads` 复制后，整段 Attention 是否真的更快。
**范围**：只比较 `投影 → split/heads → RoPE → KV cat → SDPA(Math) → merge` 这一段，不加载模型、不跑 Benchmark、不改任何集成分支。

## 运行

```bash
python tools/bench_qkv_layout.py --device cuda:0
```

默认参数对应 `load2_b8_l32_g256` 的 Attention 段：`B=8`、prefill `L=32`、`E=1536`、`H=16`、`D=96`、`rotary=48`、`mp_num=8`。
`--iters 50` / `--profile-iters 5` 可按机器负载调整；**两种布局必须在同一进程、同一会话内比较**（跨会话基线差 5~9%，见 `docs/QUANT_COMPONENTS.md`）。

## 判读顺序

按顺序看，任一步不成立就停，不要跳步：

| # | 看什么 | 通过标准 | 不通过说明 |
|---|---|---|---|
| 1 | `permutation check` 的 q/k/v | 三项全部 `bitwise equal` | 置换表或 split 索引有错，后面所有计时无意义 |
| 2 | decode 的 `copy` 次数 | 从 ~567 次/步 降到接近 0 | 没降到 0 说明 copy 另有来源（不是 `_split_heads`），回查 `docs/analysis/copy-attribution/REPORT.md` |
| 3 | `v` 的 stride | grouped 为 `(…, 4608, 1)`，interleaved 为 `(…, 1536, 1)` | 若 grouped 仍是 1536，说明 `v` 被某处提前连续化了，方案收益需重新定位 |
| 4 | `device ms/call` | grouped ≤ interleaved（同会话噪声 <2%） | grouped 更慢 → **方案 B 关闭**，并按第 5 条定位 |
| 5 | `gemm` / `softmax` / `other` 的分项时间 | 各项差值与总差值自洽 | 若 `gemm` 明显变慢，是 rocBLAS 对 strided `v` 的 repack 代价（对应 REVIEW §6.4 的 Unknown） |
| 6 | `peak` 显存 | grouped 应下降（648 次复制消失） | 不降说明复制没消除，回到第 2 条 |

## 输出里两个容易误读的字段

- **`copy` / `cat` 是"次数 + 累计设备时间"**，不是内核名字条数。名字计数在两种布局下永远是 1~3 条，看不出差别——这正是本脚本上一版的缺陷。
- **`device ms/call` 用 CUDA event 计时、无 Profiler 附着**，与下面的 Profiler 分项不是同一种口径；Profiler 有固定开销，**不要拿分项之和去对 `device ms/call`**。

## 结论落点

- 通过：按 REVIEW §8 第 6 条，才进入模型级方案 B 实现（权重行置换 + `split` 索引）与四负载验收。
- 不通过：记录"复制确实归零、但整段未变快"的实测，**方案 B 关闭**，理由写进 `docs/analysis/sdpa-qkv-contiguity/REVIEW.md` 的结论表，等级从 Inferred 升级为 Confirmed（实测）。

## 实测记录（2026-10-31，gfx936）

| 提交 | prefill 交错 / 分组 | decode 交错 / 分组 |
|---|---|---|
| `2777cab` | 1.0106 / 0.9534 ms | 崩溃（rotary 表长度 bug） |
| `5449a30` | 1.0232 / 0.9675 ms | 0.9369 / 0.8780 ms（−6.3%） |
| `fba71c6` | 1.0280 / 0.9719 ms | 0.9375 / 0.8798 ms（−6.1%） |

decode 的 `copy` 从 12x/0.042 ms 降到 9x/0.028 ms，但墙钟少了 58 µs、设备累计只少 7 µs：
**收益主要来自少掉 6 次内核调度，不是少搬数据。**

### 判读表第 1 条只适用于 prefill

decode 的 q/k/v 与输出**不会**逐位一致，这是实测结论，不是脚本缺陷：

| 对照 | 结果 |
|---|---|
| 同布局重跑 | 逐位一致 |
| `W.clone()`（同值、换地址） | 逐位一致 |
| 置换后 | 29671/36864 不同，max\|Δ\|=2.899e-04 |
| decode 输出 | 561/12288 不同，max\|Δ\|=6.470e-03 |

所以 decode 的验收判据只能是「跨布局差值落在同布局重跑的噪声底内」，而这里噪声底是 0、跨布局是 3e-4——
**逐位一致在小 M GEMM 上不可达**，模型级验收必须改用 Token 一致率（见 REVIEW §7.5）。

