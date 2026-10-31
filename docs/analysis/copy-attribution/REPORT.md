# GPU Copy 归因（v2）：addmm / KV cat / `_merge_heads`

> **v2 更正说明**：v1 断言「`aten::addmm` 下 1104 条设备活动全部是 GEMM kernel、不存在 copy」，该结论已作废。
> 原因：v1 只按事件类别（`kernel` / `gpu_memcpy`）分类，**从未读取 kernel 符号名**。lcr 指出的 copy 是**符号分类**而非 `gpu_memcpy`，v1 的口径看不见它。
> v2 补上符号枚举后确认：`aten::addmm` 名下确有 **440 个 copy 符号内核，合计 2.348 ms**，与 lcr 的数字完全一致。

分析对象：`fp32-integrated-profile/short.MAyMLL`，提交 `40c8d8c`，负载 `load1_b1_l32_g256` 与 `load2_b8_l32_g256`，`--profile-tokens 8`。
采集特点：**`module coverage = 0.0%`**（`main/` 那次未启用 module scopes，`modules/` 那次未导出 trace）；**`record_shapes` 关闭**，全部事件 `input_dims = Unknown`。
方法：`tools/attribute_copies.py`，`correlation → cuda_runtime → cpu_op`，并逐条枚举 kernel 符号名（不做名称归类）。

---

## 摘要

1. **`aten::addmm` 下确实存在 copy 符号内核**：B8 为 **440 个 `elementwise_kernel<128,2,gpu_kernel_impl>`，合计 2348.3 µs**；另有 **224 个 `Cijk_S`**。两个数字与 lcr 引用的 440 / 2.348 ms / 224 完全吻合。
2. **B1 与 B8 的机制不同**：B1 下 `addmm` 关联 **385 个 `Memcpy DtoD`（966.1 µs）**，而 `elementwise_kernel` 只有 55 个；B8 下 `DtoD` 为 0、`elementwise_kernel` 为 440。**只按 memcpy 统计会在两个 batch 上得出相反结论。**
3. **计数自洽**：`440 = 432 + 8`（432 = 27 层 × 8 次前向 × 2 个投影，8 = `lm_head`）；`Cijk_S 224 = 216 + 8`。即**每个 `addmm` 调用配 1 个 GEMM 内核 + 1 个逐元素内核**。
4. **「这 440 个在复制什么」只能推断到「bias 广播写输出」这一层**：库层旁证是 `rocblas_sgemm(..., beta=1, ...)`，beta=1 要求 C 预装 bias。但**trace 没有形状、没有数据值，不能证明**。
5. `aten::cat` 的 811 次全部是 `CatArrayBatchedCopy`（3 个模板实例），合计 10.31 ms；`aten::copy_` 的 756 次全部是 `elementwise_kernel`（3432.2 µs）。
6. **`aten::copy_` 与 `aten::addmm` 下的逐元素内核是同一个符号**，因此符号无法区分用途，只能靠 ATen 父算子区分。

---

## 1. 「copy」的三种口径（必须先分开）

| 口径 | 定义 | B8 实测 | B1 实测 |
|---|---|---:|---:|
| `gpu_memcpy` | 设备侧 memcpy 事件（HtoD/DtoH/DtoD） | **2** | **387** |
| copy 符号内核 | 符号名属于搬运/逐元素族的内核 | **1196**（addmm 440 + copy\_ 756） | 730 |
| ATen `aten::copy_` 算子 | 该算子名下的设备活动 | 758 | 677 |

v1 报告只统计了第一种，因此看不到第二种——这正是争议的来源。

## 2. `aten::addmm` 的符号级构成

### B8（`load2_b8_l32_g256`）：1104 条，全部 `kernel`，`gpu_memcpy = 0`

| Kernel 符号 | 次数 | 设备时间 |
|---|---:|---:|
| `Cijk_Alik_Bljk_SB_MT64x16x16_SE_AMAS3_...` | 189 | 10409.0 µs |
| `Cijk_Alik_Bljk_SB_MT32x16x16_SE_AMAS3_...` | 189 | 9402.1 µs |
| `Cijk_Alik_Bljk_SB_MT128x128x16_SE_AMAS3_...` | 27 | 4486.4 µs |
| `Cijk_Alik_Bljk_SB_MT128x128x16_SE_AMAS3_...`（另一实例化） | 27 | 4315.8 µs |
| **`at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl...>`** | **440** | **2348.3 µs** |
| **`Cijk_S`** | **224** | **1859.8 µs** |
| `Cijk_Alik_Bljk_SB_MT16x16x32_SE_AMAS3_...` | 8 | 74.4 µs |
| 合计 | **1104** | |

### B1（`load1_b1_l32_g256`）：1104 条 = 719 kernel + 385 `gpu_memcpy`

| Kernel 符号 | 次数 | 设备时间 |
|---|---:|---:|
| `Cijk_Alik_Bljk_SB_MT32x16x16_SE_AMAS3_...` | 189 | 11355.5 µs |
| `Cijk_Alik_Bljk_SB_MT32x32x16_SE_AMAS3_...` | 189 | 8370.7 µs |
| `Cijk_Alik_Bljk_SB_MT64x32x16_SE_AMAS3_...` | 27 | 1607.4 µs |
| `Cijk_Alik_Bljk_SB_MT32x32x16_SE_AMAS3_...`（另一实例化） | 27 | 1540.0 µs |
| **`Memcpy DtoD (Device -> Device)`** | **385** | **966.1 µs** |
| **`Cijk_S`** | **224** | **1137.0 µs** |
| `at::native::elementwise_kernel<128, 2, ...>` | 55 | 232.0 µs |
| `Cijk_Alik_Bljk_SB_MT16x16x32_SE_AMAS3_...` | 8 | 75.7 µs |

**同一份采集、同一提交、同一模型，B1 与 B8 的搬运形态完全不同。** 任何「addmm 有没有 copy」的结论都必须标明 batch。

## 3. 与 lcr 数字的核对

| lcr 的表述 | 本次实测 | 是否吻合 |
|---|---|---|
| B8 有 440 次 `aten::addmm` | GEMM 内核 440 次（189+189+27+27+8） | ✅ |
| 每次关联一个主 GEMM + 一个 copy 符号 Kernel | 440 GEMM + 440 elementwise | ✅ |
| 440 个 copy 符号 Kernel 合计 2.348 ms | 2348.3 µs | ✅ |
| 另有 224 个 `Cijk_S` 辅助 Kernel | 224 | ✅ |
| copy 是 GPU Kernel 的符号分类 | 符号为 `elementwise_kernel<128,2,gpu_kernel_impl>`，类别 `kernel` | ✅ |

## 4. 这 440 个逐元素内核在做什么

**直接证据（trace）**：它们由 `aten::addmm` 直接启动（`correlation → runtime → cpu_op` 唯一链路，证据级 A），数量为 `432 + 8`，即「每个 `addmm` 调用配 1 个」。

**旁证（库层，来自 `data/fc-out-p0`）**：fc_out 形状的单次调用被派发为

```
rocblas_sgemm,T,N,1536,8,6144,1,...,1,...
                                    ↑ beta = 1
```

`beta = 1` 意味着 `C = alpha·A·B + 1·C`，**C 必须先装好 bias**。因此在该形状下，PyTorch 需要先做一次 bias 广播写入输出缓冲，再调 GEMM。

**判定分级**：

| 结论 | 证据等级 |
|---|---|
| 440 个逐元素内核由 `aten::addmm` 直接启动 | **直接（trace）** |
| 它们是通用逐元素内核，不是 `gpu_memcpy` | **直接（trace 符号）** |
| 它们执行的是 **bias 广播写输出** | **推断**（trace 无形状、无数据值；依据是 beta=1 与「每调用 1 次」的计数） |
| 它们与输出布局转换或 GEMM 临时缓冲有关 | **无证据** |

`Cijk_S` 的作用同理：只能记录它是 Tensile 家族辅助内核、216+8 次，**trace 无法证明其语义**。

## 5. KV cat 的细分

`aten::cat` 811 次，全部 `kernel`，无 memcpy：

| 符号 | 次数 | B8 时间 |
|---|---:|---:|
| `at::native::(anonymous namespace)::CatArrayBatchedCopy`（实例 A） | 486 | 5905.9 µs |
| `CatArrayBatchedCopy`（实例 B） | 324 | 4391.5 µs |
| `CatArrayBatchedCopy`（实例 C） | 1 | 7.5 µs |
| 合计 | **811** | **10305.0 µs** |

**能说的**：KV 拼接走的是专用 `CatArrayBatchedCopy` 内核，是 kernel 而非 memcpy，B8 下占设备时间约 12.7%。
**不能说的**：811 次里有多少属于 KV cache、多少属于 RoPE 或其他拼接路径。原因有二——该采集 `module coverage = 0%`，且无形状；仅凭模块作用域或计数都定不了。三个模板实例化（486/324/1）提示存在不同形状/参数的 cat，但**无法映射到具体调用点**。

## 6. `aten::copy_` 的细分

| 符号 | 次数 | B8 时间 |
|---|---:|---:|
| `at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl...>` | 756 | 3432.2 µs |
| `Memcpy DtoH` | 1 | 26.5 µs |
| `Memcpy HtoD` | 1 | 2.2 µs |

**关键限制**：`aten::copy_` 下的这个符号与 `aten::addmm` 下的 440 个是**完全相同的符号**。说明它是 PyTorch 的通用逐元素包装（`gpu_kernel_impl`），**符号本身不能区分「bias 广播」「contiguous 复制」或其他用途**，只能靠 ATen 父算子区分。

因此 `_merge_heads().contiguous()` 的归属仍无法确认：`aten::contiguous`、`aten::clone` 在本采集中都**没有**直接关联的设备活动，756 次 `copy_` 也没有模块作用域可回溯。**v1 报告已声明这一点，v2 维持该结论。**

## 7. `fc_out` / `fc_in` 的计数问题（P0-2）—— 已解决，但先纠正一个口径

**重要更正**：下面表格里的 432 / 648 / 24 是**设备内核数**，不是**调用数**。

profiler 自带的 `module_ops.csv`（可靠报表）显示：`fc_in` 与 `fc_out` 在 8 token 窗口内各自有 **216 次 `aten::addmm` 调用**（27 层 × 8 次前向），`lm_head` 8 次。即**调用数完全相同**；差异只在于每次调用派发的**内核个数**。

本结论已用修正后的归因工具重跑验证：模块归属改为「同一线程上完全包含 ATen 算子 CPU 区间的最近模块注解（原生父链）」，GPU 注解只作旁证、不再作为主归属；`module coverage` 由 99.5% 降至 88.1%（拿不到父链的即不归属），但 `fc_in` / `fc_out` 的拆分**不变**。

在 `profiles-manual` 采集上按模块 × 符号拆分 `aten::addmm` 的**内核**：

| 模块 | Kernel 符号 | 次数 | 设备时间 |
|---|---|---:|---:|
| `mlp.fc_in` | `Cijk_Alik_Bljk_MT64x16x16` | 189 | 10444.8 µs |
| `mlp.fc_out` | `Cijk_Alik_Bljk_MT32x16x16` | 189 | 9258.4 µs |
| `mlp.fc_out` | `Cijk_Alik_Bljk_MT128x128x16` | 27 | 5237.9 µs |
| `mlp.fc_in` | `Cijk_Alik_Bljk_MT128x128x16` | 27 | 4496.0 µs |
| **`mlp.fc_out`** | **`Cijk_S`** | **216** | 1912.6 µs |
| `mlp.fc_in` | `direct_copy_kernel_cuda(at::TensorIteratorBase&)` | 216 | 1384.3 µs |
| **`mlp.fc_out`** | `direct_copy_kernel_cuda(...)` | 216 | 935.2 µs |
| `lm_head` | `Cijk_Alik_Bljk_MT16x16x32` | 8 | 72.8 µs |
| `lm_head` | `Cijk_S` | 8 | 31.7 µs |
| `lm_head` | `direct_copy_kernel_cuda(...)` | 8 | 30.4 µs |

**账目完全对齐：**

```
fc_in   = 216 GEMM + 216 copy                 = 432
fc_out  = 216 GEMM + 216 copy + 216 Cijk_S    = 648   ← 多出的 216 就是 Cijk_S
lm_head =   8 GEMM +   8 copy +   8 Cijk_S    =  24
合计                                            = 1104  ✓
```

结论：`fc_out 648 / fc_in 432` **不是统计错误，也不是重复归属**；差异全部来自 `Cijk_S`——`fc_out` 的**每次调用**多派发一个 rocBLAS 辅助内核，`fc_in` 没有。`Cijk_S` 在 `fc_out`（K=6144, N=1536）与 `lm_head`（K=1536, N=32）上出现，在 `fc_in`（K=1536, N=6144）上不出现；具体的触发条件仍取决于 rocBLAS 选中的 solution，trace 无法判定。

**同时确定了 copy 内核的真实符号**：`216 + 216 + 8 = 440`，即 `direct_copy_kernel_cuda(at::TensorIteratorBase&)`。另一份采集里同一位置显示为 `at::native::elementwise_kernel<128, 2, gpu_kernel_impl>`，两者是同一族 TensorIterator 逐元素内核的不同符号形式。`direct_copy_kernel_cuda` 正是 PyTorch `aten::copy_` 的实现内核。

**证据链（三条独立来源指向同一解释）：**

| 来源 | 内容 |
|---|---|
| trace 符号 | `direct_copy_kernel_cuda`，即 `aten::copy_` 的内核 |
| trace 计数 | 每次 `addmm` 恰好 1 个，440 = 216 + 216 + 8 |
| 库层（`fc-out-p0`） | `rocblas_sgemm(..., beta = 1, ...)`，beta=1 要求 C 预装 bias |

因此「bias 先由 copy 内核广播写入输出缓冲，再以 beta=1 调用 GEMM」是**强旁证支持的结论**，但仍缺形状与数值的直接验证，故未标为"已证明"。

## 8. 本报告不能支持的结论

- 不能把任何数字外推到其他采集、其他分支或其他 batch；
- 不能给出 tensor 形状或 stride（`record_shapes` 关闭，全部 `Unknown`，未用源码推导值代替）；
- 不能证明 440 个逐元素内核就是 bias 广播（只是与 `beta=1` 和计数结构相符的最可能解释）；
- 不能证明 `Cijk_S` 的语义，也不能确定它在 `fc_out`/`lm_head` 出现而 `fc_in` 不出现的触发条件（缺形状/数值）；
- 不能把 811 次 cat 全部归为 KV cache，也不能把 756 次 copy_ 归为 `_merge_heads`；
- 不能把 8 token 的短窗口当作完整 Benchmark。

## 9. 复现

```bash
# 归因（纯 CPU，不需要 torch）
python tools/attribute_copies.py <short.MAyMLL 目录> --output out/attr-fp32-integrated
```

产物：`attribution.json`（含 `pairs`：`direct_aten × module_group × kernel_name` 的完整枚举）与 `<trace>-events.csv`（逐事件：category、correlation、External id、ts、dur、direction、direct_aten、module_path、evidence、input_dims）。

## 10. 建议的下一步（按优先级）

| 优先级 | 工作 | 需要的条件 |
|---|---|---|
| P0 | 确认 440 个逐元素内核是否为 bias 广播 | 一次开 `record_shapes` 的采集，或对比 `bias=None` 的同一形状调用 |
| P0 | 解释 `fc_out` / `fc_in` 拆分 | 一次 **同时**导出 trace 与 module scopes 的采集 |
| P1 | 把 cat 拆到 KV / RoPE | 同上（模块作用域），或在源码中为调用点加 `record_function` |
| P1 | 把 copy_ 拆到 `_merge_heads` | 同上 |
| P2 | 单变量消融验证端到端收益 | 归因确认后再做 |

前三项都只需要**一次带 `--module-scopes --trace` 且开启 `record_shapes` 的短采集**，不必重跑完整 Benchmark。
