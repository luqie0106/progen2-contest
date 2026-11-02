# Phase 2A 结果与审查材料（pilot + fill 定位 + v2 协议）

日期：2026-11-01
分支：`feat/hip-graph-decode`（HEAD 以 `git rev-parse origin/feat/hip-graph-decode` 为准）
提交范围：`tools/phase2a_mlp_graph_bench.py`、`docs/analysis/hip-graph-decode/{PHASE0_1,PHASE2A_DESIGN,PHASE2A_RESULTS}.md`
状态：**Phase 2A v3 正式复测 PASS（`PROCEED_TO_27_LAYER`）**。pilot 判定 `STOP`（§8）、fill 已定位（§7）、
v2 协议（§9）、v3 协议与修复（`PHASE2A_V3.md`）。正式复测证据见 §11，与 pilot 分目录保存。

> **后续**：lcr 审查后，最终判定口径与实现修复见 `PHASE2A_V3.md`（P5 分形状阈值、N2 近零绝对误差、
> L3 分列、L4/L5 包络、L6 真实 cross-shape、23 项回归）。正式复测证据写独立
> `--output-root .../hip-graph-phase2a-v3`，不覆盖本文引用的 pilot 证据。

---

## 0. 一句话结论

单层真实 MLP 的 HIP Graph replay 在 DCU(BW) 上**真实发生且净更快**：B1 host −45.6%、净 sync −20.4%，B8 host −45.2%、净 sync −15.2%；但 `torch.cuda.CUDAGraph.replay()` 每次固定多 2 个「1 元素 int64 fill」kernel（C++ 内部，非 Python 可除），使设备侧 +13.9%(B1)/+17.3%(B8)。v1 的 P4「设备零退化」因此不成立；经用户确认，v2 把 P4 改为净延迟、P5/N2 改语义后待重跑判定。**27 层集成与否以 v2 判定为准，尚未进行。**

---

## 1. 运行环境与身份

| 项 | 值 | 证据 |
|---|---|---|
| Torch / HIP | 2.4.1 / 6.1.25065 | pilot `result.json` `env` |
| 设备 | `BW`（gfx936）`cuda:0` | 同上 |
| pilot 运行提交 | `365f80b269800624998c156d86f781a5d42c95f9` | `result.json.git_commit` |
| diagnostic 运行提交 | `36a38b86a15646cce593d3853db5e1f517480cb9` | `diagnose.json.git_commit` |
| fill-trace 运行提交 | `5c4fc5ade49224632098b6b97ccb622b821e3d24` | `fill_trace.json.git_commit` |
| 权重 | `progen2/checkpoints/progen2-medium/pytorch_model.bin`（3,060,333,315 B） | `ls -la` |
| 测试层 | `transformer.h.0.mlp`，`fc_in.weight` sha256 前缀 `3adfa1ddc25260b1540f34a087ee2e1be38659633fb723d80350483d7baba2b0`，shape `[6144,1536]` | `result.json.model` |

一致性前提（代码核对，`PHASE0_1.md` §2/§5.5）：`ProGenMLP.forward = fc_in → act → fc_out → dropout`，`resid_pdrop=0.0` → dropout 恒等；`FusedNewGELU` 需 `inference_mode`；`fused_gelu` 每次 `empty_like` 输出。integration 最新 `6587f9b`，本分支已合并。

---

## 2. 四组计时（median，µs；原始 10 轮全保留在 `result.json`）

| 组 | B1 host | B1 event | B1 sync | B8 host | B8 event | B8 sync |
|---|---:|---:|---:|---:|---:|---:|
| G0 Eager | 180.21 | 180.01 | 180.29 | 186.17 | 185.98 | 186.26 |
| G1 Eager+copy | 189.84 | 189.66 | 189.92 | 201.15 | 200.95 | 201.25 |
| G2 Graph+copy | **98.05** | 143.26 | **143.57** | **102.05** | 157.68 | **157.98** |
| G3 replay-only | 87.91 | 140.55 | 140.86 | 90.55 | 153.33 | 153.63 |

- host G2/G0：B1 **0.544**，B8 **0.548**；
- sync G2/G0：B1 **0.796**，B8 **0.848**；
- G3 sync/G0：B1 **0.781**，B8 **0.825**；
- 输入拷贝 host 增量 G1−G0：B1 9.6 µs，B8 15.0 µs。

---

## 3. Profiler 调用明细（每 call）

| 组 | B1 kernel_launch | B1 memcpy | B1 graph_launch | B1 设备活动 | B1 kernel 活动 | B8 kernel_launch | B8 memcpy | B8 graph_launch | B8 设备活动 | B8 kernel 活动 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 | 4 | 2 | 0 | 6 | 104.52 | 6 | 0 | 0 | 6 | 116.13 |
| G1 | 4 | 3 | 0 | 7 | 105.11 | 6 | 1 | 0 | 7 | 119.96 |
| G2 | 2 | 1 | 1 | 9 | 119.06 | 2 | 1 | 1 | 9 | 136.22 |
| G3 | 2 | 0 | 1 | 8 | 118.20 | 2 | 0 | 1 | 8 | 135.67 |

设备活动名（B1，20 次）：`Cijk_Alik_Bljk_MT32x16`×1、`Cijk_Alik_Bljk_MT32x32`×1、`Cijk_S`×1、`_gelu`×1（=4 MLP kernel），加 `Memcpy DtoD`（G0 2、G2 3），G2/G3 再加 `FillFunctor<long>`×2（见 §7）。

**P4d 设备侧开销**：`kernel_activity(G2)/kernel_activity(G0)` = B1 **1.139**、B8 **1.173**（含 2 个 fill + 输入拷贝，非纯图内 kernel 差异）。

---

## 4. 数值（ULP / 相对误差）

### 4.1 pilot 全量（8 输入 × 16 次；旧版 `max ULP` 口径）

| 形状 | control max ULP | graph max ULP | control p99(max) | graph p99(max) | control fraction>1 | graph fraction>1 |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 384 | **832** | 21.95 | 24.0 | 0.1354 | 0.1367 |
| B8 | 32768 | 26624 | 4.0 | 4.0 | 0.0712 | 0.0717 |

graph 全部有限、响应输入（`graph_finite=true`、`responds_to_input=true`）。

### 4.2 近零诊断（diagnostic，单输入 16 次；`--diagnose`）

| 项 | control | graph |
|---|---:|---:|
| max ULP | 36 | 36 |
| p99 ULP | 2 | 2 |
| 最坏元素 `|ref|` | 0.002238 | 0.002238 |
| max ULP（`|ref|≥1e-3`） | 36 | 36 |
| max 相对误差 | 3.7449e-6 | 3.7449e-6 |
| `|ref|<1e-3` 占比 | 0.0 | 0.0 |

判读：B1 的 832 vs 384 与 B8 的 32768/26624 由**更接近零的元素**主导（ULP 距离在 |x|→0 无界）；在排除近零后 graph 与 eager 分布一致。v1 的 `max ULP` 门槛是度量定义问题，不是 graph 引入误差。

### 4.3 逐算子（16 次同输入；定位根因）

| 算子 | B1 逐位一致 | B1 max ULP | B8 逐位一致 | B8 max ULP |
|---|---:|---:|---:|---:|
| fc_in | 是 | 0 | 是 | 0 |
| GELU | 是 | 0 | 是 | 0 |
| **fc_out** | **否** | **64** | **否** | **6144** |

**结论**：eager 非确定性根因定位为 **fc_out**（K=6144 的 addmm，含 `Cijk_S` 归约），不是笼统的「rocBLAS GEMM 非确定」；fc_in/GELU 在 16 次内逐位稳定。

---

## 5. 生命周期（B1）

| 项 | 结果 |
|---|---|
| NaN 哨兵被覆盖 | true |
| `static_in`/`static_out` 指针稳定（1000 次 replay 前后） | true |
| 设备内存增长（allocated / reserved） | 0 / 0 B |
| A→B→A 第二次 A ULP | max 20，p99 2 |
| eager/graph 交替 50 次 | ok，max 66 ULP |
| capture 后 eager | max 16 ULP |

Capture 成本：B1 0.1106 s，B8 0.1040 s（捕获前后显存 ≈75 MB）。

---

## 6. fill 定位（`--fill-trace`）

- `Tensor.fill_` monkeypatch **未触发**（`python_fill_calls=[]`），`with_stack` 的 `stack=[]` → **C++ 内部、非 Python 层**；
- `aten::fill_` 的 `input_shapes=["[1]","[]"]`、内核名 `FillFunctor<long>` → **填的是一根 1 元素 int64 张量**，每次 `graph.replay()` 填 2 次，设备侧各 ~2.4–5 µs，CPU 侧各 ~5–26 µs；
- 这 2 个 fill 对应 profiler 里的 2 次 `hipLaunchKernel`，**在图外**由 replay 包装层发出（图内只有 4 个 MLP kernel）；
- 之前 `--fill-trace` 用 `CUDAGraph.enable_debug_mode()/debug_dump()` 的尝试在 ROCm 上 `debug_dump` 会释放 graph、随后 replay 硬崩，且 DOT 空（35 B）；已弃用。

**结论**：是 `torch.cuda.CUDAGraph.replay()` 在此 ROCm 构建上的固定开销，Python 侧不可除；要消除只能绕开高层 API 直接写原生 HIP graph（另一套实现，本阶段不做）。

---

## 7. v1 门槛逐项结果

| 门槛 | 结果 | 分类 |
|---|---|---|
| P1 host B1 ≤0.90× | **PASS**（0.544） | — |
| P2 host B8 ≤0.95× | **PASS**（0.548） | — |
| P3 host B1 G3 ≤0.60× | **PASS**（0.488） | — |
| P4 设备零退化 ≤1.10× | FAIL（1.139 / 1.173） | 真实设备开销（fill+copy） |
| P5 graph_launch==n 且 kernel_launch==0 | FAIL（kernel_launch=2/call） | 门槛假设错误（replay 有 2 fill launch） |
| P6 host IQR/median ≤0.30 | FAIL | **代码 bug**（读 `p25` 键名，应为 `host_us_p25`，已修） |
| N1 哨兵覆盖 | PASS | — |
| N2 max ULP ≤对照 | FAIL（832>384） | 度量定义问题（近零无界），非真实误差 |
| L1–L5 | 全 PASS | — |

v1 判定：`STOP`。

---

## 8. 协议修订 → v2（用户确认）

| 门槛 | v1 | v2 |
|---|---|---|
| P1–P3 | 不变 | 不变 |
| P4 | 设备零退化 | **净延迟**：B1 sync ≤0.90×、B8 ≤0.95× |
| P4d | — | 仅报告设备侧 `kernel_activity(G2)/kernel_activity(G0)` |
| P5 | kernel_launch==0 | `graph_launch==n` 且 `kernel_launch ≤3/call` 且 `G3.sync <0.80×G0` |
| P6 | — | 修键名后生效 |
| N2 | max ULP | `|ref|≥1e-3` 的 ULP max/p99 ≤ max(1, control)；fraction>1 ≤ control+0.01；max 相对误差 ≤ max(1e-5, control) |

预填 v2 的 pilot 读数（供审核，**不是 v2 正式判定**）：P1–P3 PASS；P4 净延迟 B1 0.796、B8 0.848 PASS；P5 graph_launch=1、kernel_launch=2≤3、G3 sync 0.781/0.825（B1<0.80）→ B1 PASS；P6 修后 IQR≈0.003 PASS；N2 近零诊断等价 PASS。B8 的 G3 sync 0.825 > 0.80，但 P5 的 `G3.sync<0.80` 只在 B1 判定（脚本实现如此，审核时请确认口径是否应放宽到 B8）。

---

## 9. 结论与待办

1. **能力**：capture/replay 真实发生（`hipGraphLaunch` 1/回放、NaN 哨兵覆盖、指针稳定、显存零增长）。
2. **收益**：单层 host −45.6%/−45.2%，净 sync −20.4%/−15.2%；设备侧 +13.9%/+17.3%（2 个 int64 fill + 输入拷贝，已量化）。
3. **数值**：graph 与 eager 分布一致（近零过滤后）；eager 非确定根因 = fc_out（K=6144 的 `Cijk_S` 归约）。
4. **待办**：① 跑 v2 判定运行（命令见 `PHASE2A_DESIGN.md` §7.2，`--output-root .../hip-graph-phase2a-v2`）；② 确认 P5 的 `G3.sync<0.80` 是否应覆盖 B8；③ 若 v2 PASS → Phase 2B/3/4/5；若 FAIL → STOP，不写 `PROGEN_HIP_GRAPH`、不做 27 层、不跑完整生成。

---

## 10. 原始产物（服务器，只读）

```
/root/hip-graph-phase2a/result.json        # pilot 全量（计时/Profiler/数值/生命周期/门槛）
/root/hip-graph-phase2a-diag/diagnose.json # 事件名/次数 + 近零 ULP
/root/hip-graph-phase2a-fill2/fill_trace.json  # fill 定位（monkeypatch + record_shapes + stack）
/root/hipgraph-phase2a/tools/phase2a_mlp_graph_bench.py  # 脚本（--check 23/23 通过）
```

复现：`PHASE2A_DESIGN.md` §7 的单行命令 + 本文 §2–§7 的数值核对。

---

## 11. v3 正式复测结果（独立于 pilot）

- 运行提交：`4eb31f49a48b50bc09c7c680dfad6502628fa6bc`（schema `phase2a-v3`）；
- 产物：`/root/hip-graph-phase2a-v3/result.json`（与 pilot 的 `.../hip-graph-phase2a/result.json` 分目录）；
- 设备 `BW`，Torch 2.4.1 / HIP 6.1.25065；权重 sha256 与 pilot 一致。

### 11.1 四组计时（median，µs）

| 组 | B1 host | B1 sync | B8 host | B8 sync |
|---|---:|---:|---:|---:|
| G0 Eager | 179.59 | 179.70 | 184.50 | 184.58 |
| G1 Eager+copy | 188.93 | 189.04 | 197.92 | 198.01 |
| G2 Graph+copy | 90.93 | 134.58 | 94.26 | 147.97 |
| G3 replay-only | 81.48 | 132.86 | 83.34 | 144.11 |

比值：host G2/G0 = B1 **0.506**、B8 **0.511**；sync G2/G0 = B1 **0.749**、B8 **0.802**；
G3 sync/G0 = B1 **0.739**、B8 **0.781**。设备侧（P4d）：B1 1.140、B8 1.162。

### 11.2 门槛结果（全部 PASS）

P0–P6、N1–N2、L1–L6 全 `true`，`gate_failures={}`，`status=passed`，`decision=PROCEED_TO_27_LAYER`。

### 11.3 数值（v3 近零过滤口径）

| 形状 | control 过滤 max ULP | graph 过滤 max ULP | control 近零 abs | graph 近零 abs | graph 过滤 rel err |
|---|---:|---:|---:|---:|---:|
| B1 | 128 | 128 | 3.81e-6 | 3.81e-6 | 8.28e-6 |
| B8 | 256 | 240 | 3.35e-8 | 2.79e-8 | 2.73e-5 |

逐算子：`fc_in`/`GELU` 16 次逐位稳定；`fc_out` 不确定（B1 max 66 ULP、B8 max 4096 ULP）——与 pilot 一致。

### 11.4 结论

Phase 2A **PASS**：单层真实 MLP 的 graph replay 在此 DCU 上真实发生、净更快、数值在 eager 对照包络内、
缓冲区/显存/跨形状生命周期干净。**下一步为 Phase 2B/3/4/5，本分支不自动实现 27 层、不合并、不跑完整生成。**
`PROCEED_TO_27_LAYER` 只表示“值得做 27 层原型”，不是性能结论或比赛成绩。
