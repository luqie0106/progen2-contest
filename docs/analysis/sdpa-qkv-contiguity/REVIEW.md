# SDPA Math Q/K/V 连续化开销：可行性评审

> **⚠️ 更正（依据 lcr 评审，2026-10-31）**：上一版「方案 B 让 SDPA 输入的形状/stride 逐项不变」**不成立**。
> 重排 `qkv_proj` 输出后，Q/K/V 仍是完整 `(B,L,4608)` 投影输出的**子视图**，L 维步长是 **4608**；原路径在 `_split_heads` 复制后得到的是**独立连续**张量，L 维步长是 **1536**。两者 stride 不同（B8 decode 示例：`(1536,1536,96,1)` vs `(4608,4608,96,1)`）。
> 因此「不会产生新复制、不会影响 BLAS」的推论作废。第 3、6.5、7 节已据此更正。方案 B 仍需按下方第 10 节的微基准流程验证。

**范围**：仅做源码、Trace 与布局可行性分析。不实现新 Kernel、不修改集成方案、不运行服务器、不新增 Benchmark。
**数据源**：
- `profiles-rs` 采集（提交 `40c8d8c`，`load2_b8_l32_g256`，8 token，1 prefill + 7 decode，`record_shapes` 开启）
- `profiles-manual` / `short.MAyMLL` 采集（同提交，无形状）
- `progen2/models/progen/modeling_progen.py`、`attention_core/core.py`（`40c8d8c`）

**证据等级**：**Confirmed**（源码或实测直接支持）/ **Inferred**（由源码或形状唯一匹配推出，未直接实测）/ **Unknown**（缺数据）。

---

## 0. 先更正 v3 的一处归因

v3 报告写「648 次 copy_ 由 **SDPA Math 内部**对 Q/K/V 做连续化」。**该归因作废**，正确来源是 `_split_heads` 的 reshape：

- 实测形状 `[8, 1, 8, 2, 96]` 唯一对应 `(B, L, mp_num, n_head//mp_num, head_dim)` = `(8, 1, 8, 2, 96)`
- 计数 `3 × 27 × 7 = 567`（decode）、`3 × 27 × 1 = 81`（prefill），恰为 Q/K/V 三份
- SDPA Math 若复制，应出现 `[8,16,1,96]` 或三维 `[128,1,96]`，分类表中**不存在**

**等级：Inferred**（形状唯一匹配 + 计数吻合；未直接看到 `_split_heads` 符号标注）。

> 该更正把 648 次的优化位置从「SDPA 内部（不可控）」移到「上游 split/reshape（可控）」，是本轮最重要的结论。

---

## 1. Q/K/V 从投影到 QK/AV 的完整布局链路

设 `B=batch, L=序列长, E=1536, H=16, D=96, mp_num=8`。

| # | 步骤 | 形状 | 是否连续 | 是否复制 | 等级 |
|---|---|---|---|---|---|
| 1 | `qkv_proj(hidden)` | `(B, L, 4608)` | 连续 | 否（Linear 输出） | Confirmed |
| 2 | `reshape(B,L,8,576)` | `(B, L, 8, 576)` | 连续 | 否（view） | Confirmed |
| 3 | `split(...,192)` → q,v,k | 各 `(B, L, 8, 192)` | **非连续**（末维 192 < 步长 576） | 否（view） | Confirmed |
| 4 | `_split_heads` 第一步 reshape | `(B, L, 8, 2, 96)` | 非连续 | 否（末维 view） | Inferred |
| 5 | **`_split_heads` 第二步 reshape** | `(B, L, 16, 96)` | 新分配 | **是 → 648 次** | Inferred |
| 6 | `value.permute(0,2,1,3)` | `(B, H, L, D)` | 非连续 | 否 | Confirmed |
| 7 | RoPE：`k_rot/q_rot` 切片 | `(B, L, H, 48)` | 非连续 | 否 | Confirmed |
| 8 | **RoPE `cat([rot, pass], -1)`** | `(B, L, H, 96)` | 新分配 | **是 → 432 次** | Confirmed |
| 9 | `key/query.permute(0,2,1,3)` | `(B, H, L, D)` | 非连续 | 否 | Confirmed |
| 10 | **KV `cat((past, new), -2)`** | `(B, H, past+L, D)` | 新分配 | **是 → 378 次** | Confirmed |
| 11 | `F.scaled_dot_product_attention` | 入参 4D 非连续 | 非连续 | **否（decode 无额外 copy）** | Inferred |
| 12 | `_merge_heads`：permute + contiguous | `(B, L, H, D)` | 新分配 | **是 → 27 次（仅 prefill）** | Confirmed |

**关键观察**：进入 SDPA 时 Q/K/V 全是**非连续 4D 视图**（第 9、6 步），而 decode 阶段**没有**任何与之形状匹配的 copy。说明 SDPA Math 的 `bmm` 直接接受这些步长，不额外连续化。

---

## 2. 648 次 copy_ 的触发条件与可规避性

| 问题 | 结论 | 等级 |
|---|---|---|
| 由 SDPA Math 内部完成？ | **否**。decode 无对应形状 copy；SDPA 直接吃非连续视图 | Inferred |
| 由上游什么触发？ | `_split_heads` 第二步 reshape 合并 `(8, 2)` → `16`，跨步长不可 view | Inferred |
| 能否通过上游布局调整避免？ | **可能**。把 `qkv_proj` 输出的分组顺序或 reshape 路径改成可直接 view 的布局 | Inferred |
| 具体改法 | 见第 5 节三个候选 | — |

**为什么第二步 reshape 必须复制**：合并 `shape=(8,2)`、`stride=(576,96)` 两维为 16 时，要求合并维步长 = 96，而 8 维实际步长是 576 ≠ 2×96=192，**无法 view**，PyTorch 回退到复制。

---

## 3. 即使去掉连续化，bmm 是否仍需要相同布局？

**这里要分两个方向**：消除 648 次复制有两条路，它们对 bmm 的影响完全不同。

### 路线 A：改 reshape 路径（保留交错的 qkv 布局）
让 `_split_heads` 用别的 reshape/permute 组合绕开复制。

| 问题 | 结论 | 等级 |
|---|---|---|
| QK/AV 的 `bmm` 是否必须连续输入？ | **不必**。decode 当前就是非连续输入且无额外 copy | Inferred |
| 去掉复制后 bmm 入参布局会不会变差？ | **会**：strides 将更不规则 | Inferred |
| 是否导致新复制或 BLAS 降速？ | **Unknown**，取决于 rocBLAS 对 strides 的处理 | Unknown |

→ **路线 A 的风险不可控，不建议优先。**

### 路线 B：重排 `qkv_proj` 的输出布局
见 6.5。

**先纠正**：上一版写「改后 SDPA 收到的张量形状与 strides 完全不变」，**这是错的**。重排后 Q/K/V 是 `(B,L,4608)` 全投影输出的**子视图**，L 维步长为 **4608**；原路径复制后是独立连续张量，L 维步长 **1536**。

| 问题 | 结论 | 等级 |
|---|---|---|
| 去掉复制后 bmm 入参是否变化？ | **会**。`value`（不进 RoPE）会以 L-stride 4608 到达 SDPA，而非原来的 1536；`query`/`key` 因 RoPE 的 cat 重新分配而恢复连续 | Inferred |
| 是否产生新复制？ | **Unknown**。更不规则的 stride 可能触发 SDPA/rocBLAS 内部 repack | Unknown |
| 是否导致 BLAS 降速？ | **Unknown**。需要实测完整 QKV→split→RoPE→SDPA 路径 | Unknown |

→ **路线 B 的不确定性并未消除**，必须按第 10 节微基准实测；它相对路线 A 的优势仅是「保留了 `_split_heads` 后 `(B,L,H,D)` 的连续语义」，而非「bmm 入参不变」。

---

## 4. KV cache 378 次 cat 的时间复核

| 问题 | 结论 | 等级 |
|---|---|---|
| 报告中的 **10.3 ms** 是 KV 专属吗？ | **不是**。模块表显示 `transformer.h.*.attn` 下 `aten::cat` **n=810，10351.0 µs**，是**全部 cat（RoPE + KV）**的总量 | **Confirmed**（模块表实测） |
| KV 专属时间是多少？ | **Unknown**。需要按形状拆分后的逐事件时长；当前数据包只有计数，无按形状的时长 | Unknown |
| 378 次 KV cat 占 cat 总数的比例 | 378 / 811 ≈ **46.6%** | Confirmed |

**因此 v3 报告里把 10.3 ms 与「KV 最大搬运」并列是不严谨的**，已在报告 v4 中改为「全部 cat 合计 10.3 ms」。

### 4.1 结合此前 KV 预分配实验的判断

| 事实 | 含义 |
|---|---|
| KV 预分配实验（`feat/kv-cache-opt`、`exp/kv-rope`）此前**没有收益** | Confirmed（既有分支结论） |
| KV cat 占全部 cat 的 46.6%，而全部 cat 合计 10.35 ms 设备时间 | Confirmed |
| 全部 cat 占设备忙碌的比例 | 约 12.8%（10.35 / 80.9 ms） |

**判断（Inferred）**：KV cat 即使全部消除，按设备时间估算上限约占总设备时间的 6%，而此前预分配实验已证明端到端无收益。**不建议重复做 KV 预分配**；若要做，应先解释此前无收益的原因（可能是 launch-bound 而非搬运-bound）。

---

## 5. 未归属的 81 次 copy_ 核对

| 形状 | 次数 | 候选解释 | 等级 |
|---|---:|---|---|
| `[[8,16,32,96],…]` | 54 = 2×27 | prefill 阶段 `key`/`value` 的转置或 bmm 前置准备 | **Unknown**（候选，未证实） |
| `[[8,16,96,32],…]` | 27 | prefill 阶段 `K^T` 布局 `(B,H,D,L)` | **Unknown**（候选，未证实） |

- 两者**只出现在 prefill**（L=32 是 prefill 特征；decode 为 1）。
- 与 decode 无关，**不影响本次 Q/K/V 连续化评估**。
- **不强行归属**：若要坐实，需要 prefill 单步的 e2e 对照或调用点标记。

---

## 6. 候选优化方案评审

### 6.1 可消除的复制

| 目标 | 现状 | 候选手段 | 风险 |
|---|---|---|---|
| `_split_heads` reshape（648 次） | 5 步合并跨步长 | 改 `qkv_proj` 分组顺序 / 改 reshape 路径 | 见 6.4 |

### 6.2 仅可迁移的复制

| 目标 | 说明 |
|---|---|
| RoPE cat（432 次） | `cat([rot, pass], -1)` 是为「rotary 只作用于前 48 维」服务的；可考虑融合进旋转 kernel（`rope_fp32_fused` 已经做了旋转融合，但 cat 仍在 forward 里）。迁移到 kernel 内不等于消除。 |
| KV cat（378 次） | 可迁移为预分配 + 直接写入；但见 4.1，端到端收益未被证明。 |

### 6.3 必须保留的复制

| 目标 | 理由 |
|---|---|
| `_merge_heads`（prefill 27 次） | permute + contiguous 是 attention 输出回到 `(B,L,E)` 的必要重排 |
| 第 5 步之后的 K/V 视图 | bmm 需要 `(B,H,·,D)` 的语义布局，permute 本身是 view，无成本 |

### 6.4 数值一致性风险

| 改动 | 风险 | 等级 |
|---|---|---|
| 改 `_split_heads` 的 reshape 路径 | **若只改布局、不改数值顺序，则结果应逐位一致**（reshape/copy 不改数值） | Inferred |
| 改 `qkv_proj` 的分组顺序 | **会改变权重解释**，必须同步改权重布局，属高危；需要完整四负载一致率验收 | Inferred |
| 让 bmm 直接吃更不规则的 strides | 若 rocBLAS 内部 repack，可能引入不同的累加顺序 → **数值可能变化** | Unknown |

> 关键：`_split_heads` 的 reshape 复制**本身不改数值**，消除它的风险主要在「新布局是否让 bmm 变慢或改变归约顺序」，而不是 copy 本身。

### 6.5 推荐方案 B：重排 `qkv_proj` 输出布局

**现状（交错布局）**

```
qkv_proj 输出 (B, L, 4608) = [g0: q(192) v(192) k(192)] [g1: q v k] … [g7: q v k]
```

`query` 取自每个组的第 0 段，因此 `query` 的 8 个组之间**跨步长为 576**（中间隔着 v 和 k）。
`_split_heads` 要把 `(8, 2)` 合并成 16，要求合并维步长 = 96，而 8 维实际步长 576 ≠ 2×96 = 192 → **无法 view，只能复制**。

**方案（按 q/v/k 分组）**

```
qkv_proj 输出 (B, L, 4608) = [ q×8 = 1536 连续 ][ v×8 = 1536 连续 ][ k×8 = 1536 连续 ]
```

此时 `query` 是 `(B, L, 1536)` **连续**张量，两步 reshape 全部退化为 view，**648 次复制归零**。

**实施方式**：把 checkpoint 里 `qkv_proj.weight` 的行按目标顺序重排一次（纯置换），并把 `torch.split(qkv_split, 192, dim=-1)` 改为 `torch.split(qkv, 1536, dim=-1)`。顺序保持 `query, value, key`（与上游一致）。

**评估**

| 项 | 结论 | 等级 |
|---|---|---|
| 可消除的复制 | 648 次（decode 567 + prefill 81） | Inferred |
| 对 SDPA 输入的影响 | **会变**：`value`（不进 RoPE）以 L-stride 4608 到达 SDPA，而非 1536；`query`/`key` 经 RoPE cat 重新分配后恢复连续 | Inferred |
| 数值一致性 | **本样本实测不成立**：列置换后 decode 投影差 `2.899e-04`、attention 输出差 `6.470e-03`（见 7.5）。同布局重跑、同值克隆均逐位一致，差异只由置换引起且可复现 | **Confirmed（实测，仅本样本）** |
| 实现风险 | 中：权重置换 + split 索引必须同时改对，错一处即全错 | — |
| 需要验收 | 四负载完整一致率 + `same/total` 必须 100% | — |
| 不涉及 | 不改 SDPA、不改 RoPE、不改 KV、不改 `_merge_heads` | Confirmed |

**相对路线 A 的真实优势**：路线 B 保留了 `_split_heads` 后 `(B,L,H,D)` 的**连续语义**（靠 view），而路线 A 让张量 stride 更不规则。但两者最终到 SDPA 的 `value` 都非连续，代价仍需实测，**不能提前断定方案 B 无下游影响**。

---

## 7. 结论汇总

| # | 结论 | 等级 |
|---|---|---|
| 1 | 648 次 copy 来自 `_split_heads` 第二步 reshape，不是 SDPA Math | **Inferred**（形状唯一匹配 + 计数吻合） |
| 2 | decode 阶段 SDPA Math 不产生额外 copy | **Inferred**（无匹配形状） |
| 3 | 10.3 ms 是**全部 810 次 cat** 的总量，不是 KV 专属 | **Confirmed**（模块表实测） |
| 4 | KV 专属时间未知 | **Unknown** |
| 5 | 消除 648 次复制有两条路线；**两条路线的下游 stride 都会变**，代价都需实测，不能提前断定无影响 | Inferred |
| 6 | 81 次未归属 copy 只在 prefill，不影响 decode 评估 | **Confirmed**（形状 L=32） |
| 7 | 不建议重复做 KV 预分配 | **Inferred** |
| 8 | 方案 B 的数值影响**不只有列置换**：本样本 decode 差 1e-4 量级，逐位一致不成立，不能推广到其他形状 | **Confirmed（实测，仅本样本）**（见 7.5；验收不能再用逐位一致） |

## 7.5 微基准实测（2026-10-31，gfx936，`fba71c6`）

**计时**（`tools/bench_qkv_layout.py`，B=8，同一进程内交错/分组各跑一遍；`device` 是 CUDA Event 区间，`host` 是 `perf_counter` 墙钟）

| 提交 | 阶段 | device 交错 / 分组 | host 交错 / 分组 |
|---|---|---|---|
| `5449a30` | prefill | 1.0232 / 0.9675 ms | — |
| `5449a30` | decode | 0.9369 / 0.8780 ms | — |
| `fba71c6` | prefill | 1.0280 / 0.9719 ms | — |
| `fba71c6` | decode | 0.9375 / 0.8798 ms | — |
| `368ddaf` | prefill | 1.0183 / 0.9542 ms | 1.0381 / 0.9751 ms |
| `368ddaf` | decode | 0.9277 / 0.8653 ms | 0.9426 / 0.8799 ms |

decode 变化：device 区间 −6.7%、host 墙钟 −6.6%；prefill −6.3% / −6.1%。
decode 设备活动：`copy` 12x/0.043 ms → 9x/0.032 ms，每次调用内核数 80 → 74。

**不能把 `host − device` 当作"主机派发余量"**：两者来自同一进程内两次独立的计时轮次，
相减不能分解成本；Event 区间本身也可能包含主机提交不及时造成的设备等待。因此差值接近
（decode 14.9 vs 14.6 µs、prefill 19.8 vs 20.9 µs）**不能**用来排除主机侧贡献。

**能说的**：本微基准的 Event 区间与同步墙钟在 group 布局下都缩短约 6~7%。
**不能说的**：机制**未确定**；`device` 区间与 Profiler 累计设备时间来自不同 pass，不能相减；
"区间内是内核执行变短还是队列间隙变短"未测。

**数值**（decode，B=8）

| 对照 | 结果 |
|---|---|
| 同布局重跑 run1/run2/run3 | 逐位一致 |
| 同值重分配 `W.clone()` ×2 | **逐位一致** |
| 置换后 vs 置换前（按列还原） | **29671/36864 不同，max\|Δ\|=2.899e-04** |
| decode q / k / v | 2.670e-04 / 2.899e-04 / 2.823e-04 |
| decode attention 输出 | 561/12288 不同，max\|Δ\|=6.470e-03 |

结论：

1. `W.clone()` 逐位一致，排除了「换一块显存」这一解释；差异由**列置换**本身引起。
2. 差异**可复现**（三次运行同一组数字），不是设备抖动——`codex/fc-out-p0-diagnostics` 记录的「八次默认调用八个位模式」是另一现象，本项目在 M=8 这里未见。
3. 该差异在 prefill（M=256）**不出现**（逐位一致），只在 decode 的 M=8 GEMM 出现；**原因未验证**，不能断言是"小 M 下的内核选择"。
4. 因此方案 B **不能**以「逐位一致」验收；只能以四负载 **Token 一致率**验收，且必须记录 logits 差异量级。
5. 以上只覆盖**本样本**（单层、单步、B=8、M=8 的合成权重），不能推广为"小 M GEMM 逐位一致不可达"这一普遍命题。

峰值显存不作为证据：三次运行 decode 峰值在 87.5 / 97.6 / 153.8 MiB 之间跳变，远大于布局差异，属分配器状态差异。

## 7.6 模型级实测（2026-10-31，`feat/qkv-grouped` @ `22bd38a`，gfx936）

方法：`tools/benchmark_inference.py --submission qkv_grouped --warmup 2 --repeat 3`。
`PROGEN_QKV_GROUPED=0` 为对照（即 FP32 baseline），`=1` 为方案 B；两进程同会话，token 与官方 FP32 参考逐字比对。

| 负载 | 对照 avg (s) | 方案 B avg (s) | 变化 | 一致率（对照 / 方案 B） |
|---|---|---|---|---|
| load1_b1_l32_g256 | 9.643 | 8.921 | **−7.5%** | 100% / 100% |
| load2_b8_l32_g256 | 9.554 | 8.955 | **−6.3%** | 100% / 100% |
| load3_b4_l32_g512 | 19.286 | 18.000 | **−6.7%** | 100% / 100% |
| load4_b4_l512_g64 | 2.538 | 2.369 | **−6.7%** | 100% / 100% |

结论：

1. 四负载 **Token 一致率全部 100%**（256/256 或 2048/2048）——方案 B 数值安全；§7.5 里 decode 投影的 2.9e-04 漂移没有翻出 token。
2. 端到端快 **6.3%~7.5%**，四负载方向一致；decode 为主的 load2 与微基准 −6.7% 吻合。
3. 收益量级与「只消除 attention 段复制」的预期一致；但机制仍按 §7.5 留空（未做同 pass 的 gap 测量）。

## 8. 进入独立实验的执行计划（依据 lcr 指示）

1. **独立分支**构造真实形状的 QKV **交错布局**与**分组布局**，不修改 `main` / `integration/fp32-optimized`。
2. 用 PyTorch 验证 `reshape` / `permute` 前后的 shape、stride、`storage alias`、数值一致性，明确哪些复制真正消失。
3. 在 gfx936 上做小规模微基准，比较**完整** QKV 投影 → split → RoPE → SDPA 路径，不能只比较 reshape。
4. 分别统计原路径与候选路径的 GPU copy kernel、cat kernel、其它新增 kernel、设备累计时间、无 Profiler 的 wall 时间。
5. 验证权重行置换对 QKV 投影结果与最终 Attention 输出的影响；任何数值差异都记录首次出现的位置，**不提前宣称逐位一致**。
6. 暂不做完整四负载 Benchmark，不合并集成分支，不修改现有 FP32 优化实现。

**触发条件**：微基准证明「复制减少 + 整段 Attention 不退化」，才提交模型级方案 B 的实现与正式验收计划。

## 9. 本评审不能支持的结论

- 不能给出 KV cat 的专属设备时间（缺按形状的时长数据）；
- 不能断言消除 648 次复制会带来端到端收益；
- 不能断言 rocBLAS `bmm` 对非连续 strides 的代价（无实测）；
- 不能断言方案 B 让 SDPA 输入不变（已更正：`value` 的 L-stride 由 1536 → 4608）；
- 不能把 8 token 短窗口当作完整 Benchmark；
- 不能把本评审的 Inferred 结论当作实测事实引用。
