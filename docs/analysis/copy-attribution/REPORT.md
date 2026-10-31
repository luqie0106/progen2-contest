# GPU Copy 归因：addmm / KV cat / `_merge_heads`（离线分析）

> ## ⚠️ 修正声明（2026-10-31，依据 lcr 反馈）
>
> **本报告第 4 节的「1104 条关联设备活动全部是 GEMM kernel」这一表述缺乏证据，已作废。**
>
> 原因：分析工具只按事件类别（`kernel` / `gpu_memcpy` / `gpu_memset`）分类，**从未读取 kernel 的符号名**。因此：
>
> - 「`addmm` 下 `gpu_memcpy = 0`」有证据；
> - 「`addmm` 下 `aten::copy_ = 0`」有证据；
> - **「全部是 GEMM kernel」是仅凭 category 作出的推断**——1104 条中完全可能包含 copy 符号家族或 `Cijk_S` 辅助内核，且这类内核归属于 `aten::addmm` 本身，本报告的统计口径看不见它们。
>
> 因此「三个假设均不成立」的判定**同样作废**，需在读出原始 kernel 符号后重做。
>
> 工具已补上符号枚举（`pairs`：`direct_aten × module_group × kernel_name`，逐字列出、不做家族归类），修订结果将另行提交。第 1、2、3 节的量化数据不受影响。

分析对象：`integration/fp32-optimized`（`40c8d8c`），入口 `rope_fp32_fused_mlp`，负载 `load2_b8_l32_g256`（B8），`--profile-tokens 8`，`--trace --module-scopes`。

采集目录：`data/profiles-manual/20261031T030526Z-integration-fp32-optimized-wjytd3zs/`
分析方法：`tools/attribute_copies.py`（`correlation → cuda_runtime → cpu_op`，另加 `gpu_user_annotation` 模块归属）
设备事件：5691（`kernel` 5689，`gpu_memcpy` 2）；模块覆盖 **99.5%**；`match=64/64`。

---

## 摘要

1. **本次采集里，`aten::addmm` 下没有任何 GPU copy**：1104 条关联设备活动全部是 GEMM kernel，`gpu_memcpy` 为 0，也没有 `aten::copy_` 挂在它下面。
2. **整份 trace 只有 2 个 `gpu_memcpy`**（1 个 HtoD 2.2 µs、1 个 DtoH 19.2 µs），都挂在 `aten::copy_` 下，合计 21 µs，与 addmm 无关。
3. **真正的搬运是 kernel 形态，不是 memcpy**：`aten::cat` 810 次 / **10.36 ms**（KV cache，位于 `ProGenAttention` 内）、`aten::copy_` 756 次 / **3.43 ms**（同模块内）。
4. `addmm` 只出现在**带 bias** 的层（`mlp.fc_in`、`mlp.fc_out`）；`qkv_proj` / `out_proj` 是 `bias=False`，走 **`aten::mm`**。差异体现在算子选择上，**没有产生任何 copy**。

**范围限定**：以上每一条都只对本次采集成立。本报告不外推到其他分支、其他配置或其他采集。

---

## 1. 先分开「copy」的两种口径

在此之前的所有讨论中，「copy 数」一直存在口径混用，必须先纠正：

| 口径 | 定义 | 本次采集 | 旧 GELU 归档报告 |
|---|---|---:|---:|
| **`gpu_memcpy`** | 设备侧的 memcpy 事件（HtoD / DtoH / DtoD） | **2** | B1 **603**，B8 **218** |
| **copy kernel** | 由算子启动的搬运 kernel（`aten::copy_`、`aten::cat` 等） | **1566**（`copy_` 756 + `cat` 810） | 未按此口径统计 |

报告里写的 `copies=603 / 218` 是**第一种**口径；`aten::copy_` 的 1757 是**第二种**。两者数量级完全不同，不能互相引用。

**因此「440 个 addmm copy kernel」这一表述在现有两份数据里都找不到对应量**（详见第 7 节）。

## 2. 设备活动总量

| category | 数量 | 说明 |
|---|---:|---|
| `kernel` | 5689 | 全部计算与搬运 kernel |
| `gpu_memcpy` | 2 | 1×HtoD（2.2 µs）+ 1×DtoH（19.2 µs），均属 `aten::copy_` |

设备忙碌合计约 **80.9 ms**；同轮 profiled wall 为 **434 ms**，设备占比约 **18.6%** —— 与完整 Benchmark 上「GEMM 仅占每步约 12.6%」的结论一致（71.9% × 18.6% ≈ 13.4%）。

## 3. 模块级分布（设备时间，按模块分组）

| 模块 | 算子 | 数量 | 设备时间 |
|---|---|---:|---:|
| `transformer.h.*.mlp.fc_out` | `aten::addmm` | 648 | 17344.2 µs |
| `transformer.h.*.mlp.fc_in` | `aten::addmm` | 432 | 16325.1 µs |
| `transformer.h.*.attn.out_proj` | `aten::mm` | 216 | 11204.5 µs |
| `transformer.h.*.attn.qkv_proj` | `aten::mm` | 216 | 10517.0 µs |
| `transformer.h.*.attn` | **`aten::cat`** | **810** | **10364.0 µs** |
| `transformer.h.*.attn` | **`aten::copy_`** | **756** | **3433.9 µs** |
| `transformer.h.*.attn` | `aten::bmm` | 432 | 2655.0 µs |
| `transformer.h.*.ln_1` | `aten::native_layer_norm` | 216 | 1677.8 µs |

模块归属方式：优先取 `gpu_user_annotation`（设备侧范围，证据级 `gpu-A`），无覆盖时回退到包裹启动调用的 CPU `user_annotation`（`cpu-A`）。未被任何注解覆盖的事件记为 `no-module-scope`，**不摊派**。

## 4. 三个假设的判定

| 假设 | 判定 | 依据 |
|---|---|---|
| bias 初始化产生 copy | **本次采集不支持** | `addmm` 下 `gpu_memcpy=0`、`aten::copy_=0`。有 bias 的层只多出 `addmm` 这个算子本身 |
| 输出布局产生 copy | **本次采集不支持** | 若成立，`addmm` 下应出现搬运 kernel 或 memcpy；实际两者皆无 |
| GEMM 临时缓冲产生 copy | **本次采集不支持** | 同上；hipBLASLt 的 workspace 未表现为设备 copy 事件 |

补充事实：`aten::copy_` 全量为 756 次 / 3.43 ms，全部落在 `transformer.h.*.attn` 内，**没有一次挂在 `addmm`、`aten::mm` 或任何投影模块下**。

## 5. 搬运的实际来源

| 来源 | 形态 | 数量 | 设备时间 | 占设备时间 |
|---|---|---:|---:|---:|
| KV cache 拼接 | `aten::cat` kernel | 810 | 10.36 ms | 12.8% |
| 未明搬运 | `aten::copy_` kernel | 756 | 3.43 ms | 4.2% |
| 设备间/机间传输 | `gpu_memcpy` | 2 | 21 µs | 0.03% |

**KV cache 的 `cat` 是单项最大的搬运开销**，且是 kernel 而非 memcpy —— 这决定了任何「减少搬运」的优化都必须针对 kernel 路径（预分配 / 直接写入），而不是针对 `hipMemcpy`。

## 6. `_merge_heads().contiguous()` 的归属边界

`aten::copy_` 的 756 次全部位于 `transformer.h.*.attn` 内。

但**模块粒度只到 `ProGenAttention`**：`_merge_heads` 是 `ProGenAttention` 的一个方法，不是 `nn.Module`，profiler 不会为它生成独立 scope。

因此本报告只能给出：

> 本次采集里 `ProGenAttention` 内有 756 次 `aten::copy_`（3.43 ms）。

`ProGenAttention` 内部唯一的 `.contiguous()` 调用在 `_merge_heads`（`modeling_progen.py:213`），这是**源码辅助的识别，不是 trace 证据**，不构成直接归属。若要坐实，需要在 `_merge_heads` 内加 `record_function` 后重新采集——属于代码改动，需另行确认。

## 7. 关于「440 个 addmm copy kernel」这一表述

该表述中的数字无法与任何已测量量对应：

| 数值 | 实际含义 | 出处 |
|---|---|---|
| `440.804` | **B1 的 profiled 墙钟毫秒数** | 旧 GELU 归档报告表格第 5 列 |
| `603` | B1 的 **`gpu_memcpy`** 事件数 | 同上，第 4 列 |
| `218` | **B8 的 `gpu_memcpy`** 事件数 | 同上 |
| — | **不存在「440 个 addmm copy kernel」这个量** | — |

且旧 GELU 归档的 `gpu_memcpy` 也从未被归因到 `addmm`：该报告只给出「全模型 addmm 关联设备活动累计 B8 33.201 ms」，并明确注明「**包含 copy 及其他投影，不能当纯 MLP GEMM 关键路径**」。

本次新采集的对应数字是：`addmm` 关联 1104 条设备活动、33.80 ms、**其中 copy 为 0**。

## 8. 两个未解释的异常（不用于任何结论）

1. **`mlp.fc_out` 648 次 vs `mlp.fc_in` 432 次**。同一前向中两者应相等，实际相差 1.5 倍。可能是单次前向内的多次调用，也可能是模块注解嵌套导致的重复归属。**在解释清楚前，不应横向比较这两个数值。**
2. **纯 ATen 汇总里 `aten::mm` 出现过两行**（21721.4 µs 与 2655.4 µs），而按模块聚合 `aten::mm` 只有 21721.5 µs（两个投影之和）。后者与 `aten::bmm` 的 2655.0 µs 过于接近，怀疑解析时标签串位。**这是工具侧待复核项，不影响第 4 节的判定**（第 4 节依赖的是 `gpu_memcpy` 计数，不依赖该行）。

## 9. 本报告不能支持的结论

- 不能说明其他分支或其他配置下的 copy 行为；
- 不能说明 `addmm` 在其他调用路径（例如带 bias 的 `lm_head` 之外、其他后端）是否会产生 layout/epilogue copy；
- 不能把「本次 addmm 无 copy」外推为「该模型任何情况下 addmm 都不产生 copy」；
- 不能给出任何 tensor 形状或 stride：profiler 未启用 `record_shapes`，全部事件 `input_dims=Unknown`，**未用源码推导的形状代替**；
- 不能把 756 次 `aten::copy_` 直接断言为 `_merge_heads`；
- 不能把本采集（8 token、含 prefill 的短窗口）当作完整 Benchmark 成绩。

## 10. 复现

```bash
# 采集（约 1-2 分钟，占用 DCU）
python -u tools/profile_inference.py --submission rope_fp32_fused_mlp \
  --load load2_b8_l32_g256 --profile-tokens 8 \
  --activities cpu+cuda --trace --module-scopes --module-report \
  --output-root data/profiles-manual

# 离线归因（纯 CPU，不占 DCU）
python tools/attribute_copies.py data/profiles-manual --output /tmp/attr-fp32-b8
```

产物：`attribution.json`（汇总 + 模块分布 + 结论）与 `<trace>-events.csv`（逐事件：category、correlation、External id、ts、dur、direction、direct_aten、module_path、evidence、input_dims）。

## 11. 遗留

- 旧 GELU 配对归档（`gelu-paired-profile.5filqE.tar.gz`）**本次未分析**，其原始文件在服务器上未找到；如需对照，需先恢复该归档。
- 第 8 节两个异常需要一次工具侧复核。
- 若需坐实 `_merge_heads`，需在代码中加 `record_function` 后重采。
