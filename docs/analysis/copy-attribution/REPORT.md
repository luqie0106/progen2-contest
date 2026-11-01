# GPU Copy 归因（v3）：addmm / KV cat / RoPE / `_merge_heads`

> **v4 更正（2026-10-31）**：本报告第 6 节把 648 次 `copy_` 归因为「**SDPA Math 内部**对 Q/K/V 连续化」，**该归因不成立**。
> 实测形状 `[8,1,8,2,96]` 与计数 `3 × 27 × 7 = 567`（decode）/ `3 × 27 × 1 = 81`（prefill）唯一对应 **`_split_heads` 的第二步 reshape**（`(B,L,mp_num,H/mp_num,D)` → `(B,L,H,D)`，跨步长不可 view）。
> 修正依据与后续可行性评审见 [`docs/analysis/sdpa-qkv-contiguity/REVIEW.md`](../sdpa-qkv-contiguity/REVIEW.md)。
> 另：第 5 节引用的 **10.3 ms 是全部 810 次 cat 的总量**（模块表实测），**不是 KV 专属**；KV 专属时间目前 Unknown。
> 第 5、6 节的形状判定本身（RoPE 432 / KV 378 / merge_heads 27）不受影响。

> **v3 补充**：本轮用带 `--record-shapes` 的新采集，把 `aten::cat` 与 `aten::copy_` 的**调用点级归属**做实（第 5、6 节）。
> 采样：`data/profiles-rs/20261031T053459Z-integration-fp32-optimized-7wplqy2t`，提交 `40c8d8c`，B8，8 token。

> **v2 更正说明**：v1 断言「`aten::addmm` 下 1104 条设备活动全部是 GEMM kernel、不存在 copy」，该结论已作废。
> 原因：v1 只按事件类别（`kernel` / `gpu_memcpy`）分类，**从未读取 kernel 符号名**。lcr 指出的 copy 是**符号分类**而非 `gpu_memcpy`，v1 的口径看不见它。
> v2 补上符号枚举后确认：`aten::addmm` 名下确有 **440 个 copy 符号内核，合计 2.348 ms**，与 lcr 的数字完全一致。

分析对象（v2 部分）：`fp32-integrated-profile/short.MAyMLL`，提交 `40c8d8c`，负载 `load1_b1_l32_g256` 与 `load2_b8_l32_g256`，`--profile-tokens 8`。
采集特点：**`module coverage = 0.0%`**（`main/` 那次未启用 module scopes，`modules/` 那次未导出 trace）；**`record_shapes` 关闭**，全部事件 `input_dims = Unknown`。
方法：`tools/attribute_copies.py`，`correlation → cuda_runtime → cpu_op`，并逐条枚举 kernel 符号名（不做名称归类）。

---

## 摘要

1. **`aten::addmm` 下确实存在 copy 符号内核**：B8 为 **440 个 `elementwise_kernel<128,2,gpu_kernel_impl>`，合计 2348.3 µs**；另有 **224 个 `Cijk_S`**。两个数字与 lcr 引用的 440 / 2.348 ms / 224 完全吻合。
2. **B1 与 B8 的机制不同**：B1 下 `addmm` 关联 **385 个 `Memcpy DtoD`（966.1 µs）**，而 `elementwise_kernel` 只有 55 个；B8 下 `DtoD` 为 0、`elementwise_kernel` 为 440。**只按 memcpy 统计会在两个 batch 上得出相反结论。**
3. **计数自洽**：`440 = 432 + 8`（432 = 27 层 × 8 次前向 × 2 个投影，8 = `lm_head`）；`Cijk_S 224 = 216 + 8`。即**每个 `addmm` 调用配 1 个 GEMM 内核 + 1 个逐元素内核**。
4. **「这 440 个在复制什么」只能推断到「bias 广播写输出」这一层**：库层旁证是 `rocblas_sgemm(..., beta=1, ...)`，beta=1 要求 C 预装 bias。**trace 有形状后仍无数据值，此条维持在推断级。**
5. **【v3】`aten::cat` 已按形状确定调用点**：811 次 = **RoPE 432**（decode 378 + prefill 54，inner 维 48）+ **KV cache 378**（past 从 32 递增到 38，inner 维 96）+ 其它 1。
6. **【v3】内核符号变体与调用点不对应**：RoPE/KV 是 432/378，而模板变体是 486/324。按符号名映射会得出错误结论，本轮改用 `Input Dims` 判定。
7. **【v3】`aten::copy_` 的主力是 SDPA Math 的 Q/K/V 连续化（648/758 = 85%）**，`_merge_heads().contiguous()` 只在 prefill 出现 27 次。**v2 关于「每层每步 4 次 copy（含 `_merge_heads`）」的假设不成立。**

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

## 5. `aten::cat` 调用点归因 —— 已确定（v3）

判定依据是 `record_shapes` 记录的 `Input Dims`，不是内核符号名。采样：`data/profiles-rs/20261031T053459Z-integration-fp32-optimized-7wplqy2t`，提交 `40c8d8c`，B8，8 token（1 prefill + 7 decode）。

`aten::cat` 的参数是 `(Tensor[] tensors, int dim)`，`Input Dims` 按参数记录，第二项 `[]` 是整数 `dim`。

| Input Dims（arg0） | 次数 | 判定 |
|---|---:|---|
| `[[8,1,16,48],[8,1,16,48]]` | **378** | **RoPE 拼接，decode**（seq=1，沿 dim=-1 拼成 96） |
| `[[8,32,16,48],[8,32,16,48]]` | **54** | **RoPE 拼接，prefill**（seq=32） |
| `[[8,16,32,96],[8,16,1,96]]` | 54 | **KV cache，decode 第 1 步**（past=32） |
| `[[8,16,33,96],[8,16,1,96]]` … `[[8,16,38,96],[8,16,1,96]]` | 54 × 6 | **KV cache**，past=33…38 |
| `[[8,1],…]`（8 个 (8,1)） | 1 | 其它 |
| 合计 | **811** | |

```
RoPE = 378（decode）+ 54（prefill）= 432
KV   = 378（7 个 decode 步 × 2 × 27 层）
其它 = 1
```

KV 的形状 `[[8,16,N,96],[8,16,1,96]]` 中 `N` 从 32 递增到 38，**历史长度逐步增长**，与 `torch.cat((past_key, key), dim=-2)` 完全一致。RoPE 的 `[8,T,16,48]` 两半各 48 拼成 96，与 `torch.cat([k_rot, k_pass], dim=-1)` 一致。

### 5.1 内核符号变体与调用点**不对应**（重要）

| 项 | 次数 |
|---|---:|
| RoPE cat | **432** |
| KV cat | **378** |
| `CatArrayBatchedCopy<4u,4,64,64>`（非 contig） | **486** |
| `CatArrayBatchedCopy_contig<4u,4,128,1>` | **324** |

**432/378 与 486/324 对不上。** 两个模板变体是按连续性/尺寸等其它因素实例化的，**不是按「RoPE vs KV」区分的**。

> 因此如果按内核符号名去映射调用点，会得出错误结论。本报告改用 `Input Dims` 判定，符号名只用于确认「是 kernel 而非 memcpy」。

## 6. `aten::copy_` 调用点归因 —— 已确定（v3）

同一采样、同一依据：

| Input Dims | 次数 | 判定 |
|---|---:|---|
| `[[8,1,8,2,96],…]` | **567 = 3 × 189** | **SDPA Math 内部对 Q/K/V 做 contiguous，decode**（3 份/层/步） |
| `[[8,32,8,2,96],…]` | **81 = 3 × 27** | 同上，prefill |
| `[[8,16,32,96],…]` | 54 = 2 × 27 | prefill 阶段 KV 相关（**待定**） |
| `[[8,16,96,32],…]` | 27 | prefill 的 permute 源布局 |
| `[[8,32,16,96],…]` | 27 | **prefill 的 `_merge_heads().contiguous()`** |
| `[[8,32]]` / `[[8,8]]` | 各 1 | 杂项 |
| 合计 | **758** | |

```
SDPA Q/K/V 连续化 = 567 + 81 = 648（占 85%）
其余                        = 110
```

### 6.1 修正 v2 的假设

v2 曾推测「756 = Q/K/V(3) + `_merge_heads`(1) = 每层每步 4 次」。**该假设不成立**：

- 实际是 `3 × 189` 的**五维**形状 `[8,1,8,2,96]`，即 Q/K/V 三份，**decode 阶段没有 `_merge_heads` 的 copy**；
- `_merge_heads().contiguous()` 只在 **prefill 出现 27 次**（`[8,32,16,96]`）。

**结论：`_merge_heads` 不是 decode 阶段的主要搬运来源，其调查优先级应下调。**

（`aten::contiguous`、`aten::clone` 在本采集仍**没有**直接关联的设备活动；实际搬运统一显示为 `aten::copy_` 下的 `direct_copy_kernel_cuda`。）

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
- 不能给出 stride（`record_shapes` 只记录 `Input Dims`，不记录 stride）；v2 部分（`short.MAyMLL` 采集）完全没有形状，全部 `Unknown`；
- 不能证明 440 个逐元素内核就是 bias 广播（只是与 `beta=1` 和计数结构相符的最可能解释）；
- 不能证明 `Cijk_S` 的语义，也不能确定它在 `fc_out`/`lm_head` 出现而 `fc_in` 不出现的触发条件；
- **【v3】cat 与 copy_ 的调用点归属只对本次 `profiles-rs` 采集成立**；`short.MAyMLL` 采集没有形状，无法用同一方法复核；
- **【v3】`[[8,16,32,96]] × 54` 与 `[[8,16,96,32]] × 27` 这两组 copy_ 的语义仍是待定项**，未并入任何结论；
- 不能把 8 token 的短窗口当作完整 Benchmark。

## 9. 复现

```bash
# v2 部分：归因（纯 CPU，不需要 torch）
python tools/attribute_copies.py <short.MAyMLL 目录> --output out/attr-fp32-integrated

# v3 部分：带形状的采集 + 归因
#   采集（约 2 分钟，占 DCU）：
#   python -u tools/profile_inference.py --submission rope_fp32_fused_mlp \
#     --load load2_b8_l32_g256 --profile-tokens 8 --activities cpu+cuda \
#     --trace --module-scopes --record-shapes --output-root data/profiles-rs
python tools/attribute_copies.py data/profiles-rs --output out/attr-rs
```

产物：`attribution.json`（含 `pairs`：`direct_aten × module_group × kernel_name` 的完整枚举）与 `<trace>-events.csv`（逐事件：category、correlation、External id、ts、dur、direction、direct_aten、module_path、evidence、input_dims）。

按 `input_dims` 聚合 cat / copy_ 的调用点：

```bash
python -c "import csv,glob,collections; f=glob.glob('out/attr-rs/*-events.csv')[0]; c=collections.Counter(); [c.update([(r['direct_aten'], r['input_dims'])]) for r in csv.DictReader(open(f)) if r['direct_aten'] in ('aten::cat','aten::copy_')]; [print(k[0],'|',k[1],'| x',v) for k,v in c.most_common()]"
```

## 10. 建议的下一步（按优先级）

| 优先级 | 工作 | 状态 |
|---|---|---|
| ~~P0~~ | ~~确认 440 个逐元素内核是否为 bias 广播~~ | 仍为强旁证；要坐实需固定输入/固定历史下的对照，或 `bias=None` 的同一形状微基准 |
| ~~P0~~ | ~~解释 `fc_out` / `fc_in` 拆分~~ | **已完成**（第 7 节）：差异全部来自 `Cijk_S` |
| ~~P1~~ | ~~把 cat 拆到 KV / RoPE~~ | **已完成**（第 5 节）：RoPE 432 / KV 378 |
| ~~P1~~ | ~~把 copy_ 拆到 `_merge_heads`~~ | **已完成**（第 6 节）：`_merge_heads` 仅在 prefill 27 次，不是 decode 主力 |
| **新 P1** | SDPA Math 的 Q/K/V 连续化占 copy_ 的 85%（648/758） | 值得单独立项：`qkv_layout` 或让 Q/K/V 天然连续 |
| P2 | 单变量消融验证端到端收益 | 归因确认后再做 |

**对优化方向的直接含义**：

| 发现 | 含义 |
|---|---|
| KV cat = 378 次 / 10.3 ms | 仍是单项最大搬运，KV 预分配/直接写入仍值得做 |
| SDPA Math Q/K/V 连续化 = 648 次 | **新的优化靶点**，比 `_merge_heads` 重要得多 |
| `_merge_heads` 仅 prefill 27 次 | 调查优先级下调 |
