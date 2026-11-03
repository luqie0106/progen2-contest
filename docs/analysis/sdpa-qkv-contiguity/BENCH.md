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
| 1 | `permutation check` 的 q/k/v（prefill，M=256） | 三项全部 `bitwise equal` | 置换表或 split 索引有错，后面所有计时无意义 |
| 2 | `copy` 次数 | 每次调用比交错布局少约 3 次（decode 12x → 9x，prefill 16x → 13x） | 没减少说明 copy 另有来源，回查 `docs/analysis/copy-attribution/REPORT.md` |
| 3 | `v` 的 stride（**只对 prefill 有意义**） | prefill：grouped 为 `(…, 4608, 1)`、interleaved 为 `(…, 1536, 1)` | decode 的 `v` 经 KV cat 后重新分配，两种布局相同且连续，**这不是失败** |
| 4 | `device=` 与 `host=` 两列 | grouped 不慢于 interleaved（同会话噪声 <2%） | grouped 更慢 → **方案 B 关闭**，并按第 5 条定位 |
| 5 | `gemm` / `softmax` / `elementwise` 分项 | 各项差值与总差值自洽 | 若 `gemm` 明显变慢，才是 rocBLAS 对 strided `v` 的 repack 代价（REVIEW §6.4 的 Unknown） |
| 6 | 峰值显存 | **不作判据** | 三次运行 decode 峰值在 87.5 / 97.6 / 153.8 MiB 间跳变，属分配器状态差异 |

> **第 2 条的计数口径**：`copy` 的 `567`（decode）/`81`（prefill）是「27 层 × 步数 × 3 份复制」的整段总数，
> 本脚本每次只跑一层一步，对应减少约 3 次。不要把 `567` 当成单次调用的期望值。

## 输出里四个容易误读的字段

- **`copy` / `cat` 是"次数 + 累计设备时间"**，不是内核名字条数。名字计数在两种布局下永远是 1~3 条，看不出差别。
- **`device=` 是 CUDA Event 区间**（设备时间），**`host=` 是 `perf_counter` 墙钟**（含主机派发）。两者不可互相替代，
  也**不能相减来分解成本**：那是两次独立轮次，且 Event 区间本身可能包含主机提交不及时造成的设备等待。
  同理不能拿一次运行的 Event 与另一次 Profiler 采集的累计设备时间相减。
- **`first mismatch at flat idx` 是首个不相等的元素**；**`max|d| … at flat idx` 是误差最大的元素**。两者通常不同，
  定位分歧要看前者。
- **`kernels=` 是每次调用的设备活动条数**（含 copy/cat 等），用于对照两边的派发次数。

## 结论落点

- 通过：按 REVIEW §8 第 6 条，才进入模型级方案 B 实现（权重行置换 + `split` 索引）与四负载验收。
- 不通过：记录"复制确实减少、但整段未变快"的实测，**方案 B 关闭**，理由写进 `docs/analysis/sdpa-qkv-contiguity/REVIEW.md` 的结论表。

## 实测记录（2026-10-31，gfx936）

**计时（ms/call）**

| 提交 | 阶段 | device（Event）交错 / 分组 | host（墙钟）交错 / 分组 |
|---|---|---|---|
| `5449a30` | prefill | 1.0232 / 0.9675 | — |
| `5449a30` | decode | 0.9369 / 0.8780 | — |
| `fba71c6` | prefill | 1.0280 / 0.9719 | — |
| `fba71c6` | decode | 0.9375 / 0.8798 | — |
| `368ddaf` | prefill | 1.0183 / 0.9542 | 1.0381 / 0.9751 |
| `368ddaf` | decode | 0.9277 / 0.8653 | 0.9426 / 0.8799 |

`368ddaf` 一轮：decode 的 device 区间 −6.7%、host 墙钟 −6.6%，prefill −6.3% / −6.1%。

**不要把 `host − device` 当作"主机派发余量"**：两者来自同一进程内两次独立的计时轮次，
相减不能分解成本；而且 Event 区间本身就可能包含主机提交不及时造成的设备等待。
本轮差值为 decode 14.9 / 14.6 µs、prefill 19.8 / 20.9 µs，**只作为两个口径各自的记录，不作分解**。

结论只到这里：**Event 区间与同步墙钟都缩短约 6~7%，机制未确定**。
`device` 区间与 Profiler 累计设备时间同样来自不同 pass，也不能相减。

decode 的 `copy` 计数 12x/0.043 ms → 9x/0.032 ms，`kernels` 80 → 74（每次调用）。

### 数值：本样本内逐位一致不成立

| 对照 | 结果 |
|---|---|
| 同布局重跑 ×3 | 逐位一致 |
| `W.clone()`（同值、换地址）×2 | 逐位一致 |
| 置换后 vs 按列还原 | 29671/36864 不同，max\|Δ\|=2.899e-04 |
| decode 输出 | 561/12288 不同，max\|Δ\|=6.470e-03 |

所以 decode 的判据只能是「跨布局差值对照同布局重跑的噪声底」：这里噪声底为 0、跨布局为 3e-4。
**该结论只覆盖本样本（M=8、B=8、单层单步）**，不能推广成"小 M GEMM 逐位一致不可达"。
模型级验收因此必须改用 Token 一致率（见 REVIEW §7.5）。
