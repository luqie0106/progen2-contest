# Load3 Attention 周边数据流融合 — 结论 NO_GAIN（无候选）

分支 `exp/load3-attn-fusion`，冻结基线 `60357ffb`（`integration/fp32-optimized`，
"Merge validated capacity-288 attention into FP32 integration"）。仅代码路径检查，未做
任何运行时代码改动，未触发 DCU 测量（任务规则：无候选则停止）。

## 主方向：Load3（B4/L32/G512，capacity=544）Math SDPA 周边

### 关键确认：Graph Dataflow Fusion 已覆盖 capacity=544/576

`graph_dataflow_fusion/solution.py:16` 的 `__init__` 预编译 `(4,544)`、`(4,576)` 的
`apply_rope_cache`；`apply_rope_cache`（`graph_dataflow_fusion/kernel.py`）对 capacity
无门槛，K/V 直接 `tl.store` 进 `self._keys/_values`。**RoPE/KV 直写不是 288 专属。**
唯一被 288 门槛限制的是 `attention_cap288` 的 Triton 融合 Attention kernel
（`attention_cap288/solution.py:43`，`capacity==288` 才换 fused step），与 RoPE/KV 直写无关。

### 6 项检查（B4/cap544，`graph_dataflow_fusion/solution.py::_step`）

| # | 项 | 现状 | 额外 Copy |
|---|---|---|---|
| 1 | Q/K/V 准备 | `qkv.split(width)` 三个 view | 无 |
| 2 | Joint RoPE 输出 | Q 旋转写入新 buffer（必要）；K/V 直写 cache | 无 |
| 3 | 静态 KV 写入 | `apply_rope_cache` 直接 store（非 `index_copy_`） | 无 |
| 4 | SDPA 输入 Layout | q 经 `transpose(1,2)` 非连续 → SDPA 内部隐式 contiguous（~24KB/layer） | 极小 |
| 5 | SDPA 输出 Layout | `transpose(1,2).contiguous().view()` 的 `.contiguous()` | 有（= 已失败的 graph-elementwise-fusion） |
| 6 | attn out → out_proj | 连续 view → GEMM | 无 |

### 为何无候选

- 全路径唯一「copy→view」候选是第 5 项的 `.contiguous()`→`reshape()`，正是历史已失败的
  Graph Elementwise Fusion（消除 27 copy 但四负载 ABBA 零收益），任务禁止重复。
- 其余 copy 均 ~24KB/layer：SDPA in/out 合计 ~1.3MB/step，对 4.37s 的 Load3（512 步）
  即便最悲观带宽估算也 <2%，不可能达到 ≥3% 晋级线。
- Load3 耗时由 joined GEMM（66MB×27/step 权重读）+ attention KV 读（26.7MB×27/step）主导，
  属 GEMM/Attention 内核范畴，任务禁止重做。

## 备选：Load2（B8/L32/G256，capacity=288，fused attention）

- kernel launch 数 B1=B8（同一 full-step graph 结构）。
- fused attention `grid=(b*h,)` 纯并行；CTA 布局 `b=bh//HEADS, h=bh%HEADS` 无 batch 串行。
- B8 joined GEMM 的 M=8 落在 BLOCK_M=16 tile 内，比 M=1 更省（摊销 66MB 权重读）。
- B8 是「摊得更开」，非调度低效；代码层面无「实际低效操作」可指认 → 依任务规则停止。

## 结论

**NO_GAIN（无候选）**。主方向与备选均未发现可达到 ≥3% 晋级线的真实冗余 Copy/中间张量写回，
依任务「找不到真实冗余直接停止 / 无明确候选停止」规则终止，未改动运行时代码。

## 复现（代码路径检查）

```bash
git checkout 60357ffb
# 见 graph_dataflow_fusion/solution.py::_step 与 graph_dataflow_fusion/kernel.py::apply_rope_cache
# 见 attention_cap288/solution.py::_allocate 的 capacity==288 派发
```
