# Graph Elementwise Fusion — Mul/Add 归因、B1/B4 差异、无拷贝融合候选

- 冻结计算基点：`aa391b66ee79db241e5aca3e4d20dd5df660fed0`（`exp/graph-dataflow-premerge`，integration 祖先 `3321e466`）
- 入口：`graph_dataflow_fusion/solution.py`（继承 `cross_module_gemm` → `full_step_graph` → …）
- 环境（据已有证据，非本轮实测）：Torch 2.4.1 / HIP 6.1.25065 / BW gfx936 / FP32 highest / TF32 disabled
- **最终结论：`NOT_TESTED`**（本机无 SSH 到 DCU；已实现候选 + 可运行测试入口，未伪造实测）

---

## 1. Mul / Add 真实来源（任务一）

证据来源：`graph_dataflow_fusion`/`cross_module_gemm`/`full_step_graph`/`mlp_native` 源码 +
`tools/decode_profile_current.py` 的归类口径 + `docs/analysis/copy-attribution/REPORT.md` +
`reports/graph-gemm-attribution/*`。**`decode.trace.kernels.csv` 与 Kineto Trace 在服务器 NFS，未入库**，
因此下面按「源码运算 → 预期独立 kernel」给出来源，具体 kernel 名→时间的唯一归因仍待该 CSV。

### 1.1 每 decode 步（27 层 + 1 次 lm_head）的逐元素运算清单

| 运算 | 每步次数 | 形状 | 归属 | 证据 |
|---|---|---:|---|---|---|
| fc_in bias add `joined[...,3W:]+bias` | 27 | [B,1,6144] | `aten::add`（独立 Add kernel） | `cross_module_gemm/core.py:project` |
| 残差 add `out + mlp + h`（两个 add） | 54 | [B,1,1536] | `aten::add`×2 | `full_step_graph/_step`、`graph_dataflow_fusion/_step` |
| position/counter `add_(1)` | 2 | 标量 | `aten::add` | `_step` 尾部 |
| SDPA scale `attn * (1/√96)` | 27 | [B,16,1,C] | `aten::mul`（独立 Mul kernel） | `F.scaled_dot_product_attention(scale=…)`，MATH 后端 |
| SDPA mask（bool→−inf） | 27 | [B,16,1,C] | `masked_fill`/`logical_not`（attention 类，**非 add**） | `_visible.view(1,1,1,-1)` |
| LayerNorm normalize/affine | 28 | [B,1,1536] | 单个 fused `layer_norm` kernel（mul/add 已融合，**非独立**） | `nn.LayerNorm` |
| GELU / RoPE 内部 mul/add | 27/27 | — | 已融合进 Triton kernel（`_gelu`/`_rope_cache`），**非独立** | `mlp_fusion/triton_gelu.py`、`graph_dataflow_fusion/kernel.py` |

### 1.2 与 task 数字的对应（源级推断，非 CSV 唯一归因）

- **Mul/step ≈ 27 个 SDPA scale mul**。B1(C=288)=0.262ms、B4(C=544)=0.754ms，比值 ≈2.9×，
  与 QK 分数张量 `[B,16,1,C]` 的 4×544/288≈7.6× 数据量 + 启动开销摊销一致。
- **Add/step ≈ 83 个独立 add**（54 残差 + 27 fc_in bias + 2 state），全部是 `[B,1,K]` 小张量、
  启动占主导 → B1/B4 几乎相等（0.531ms / 0.529ms）。
- **尚未确认**：LayerNorm 在本 HIP 版本是否真的单 kernel（若非，则 LN 的 normalize mul/affine add
  会额外贡献若干 mul/add）；SDPA scale 是否为 `aten::mul` 而非被 bmm 折叠；mask 是 `masked_fill`
  还是 additive `add`。这些需 `decode.trace.kernels.csv` 的 kernel 名才能唯一判定，本报告不猜。

---

## 2. B1/B4 每步 28 次 Kernel/DtoD 差异（任务二）

已知：B1=551 kernel + 29 DtoD；B4=579 kernel + 1 DtoD；两者每步均为 **580** 条设备活动。
差 = 28 次（29−1=28 个 DtoD；579−551=28 个 kernel）。**B1 多 28 个 DtoD、少 28 个 kernel。**

### 2.1 结论

这 28 次差异 = **27 层 fc_out 的 bias 预写 + 1 次 lm_head 的 bias 广播**，因 batch 维度跨越
「单行 memcpy / 多行逐元素广播」的分发阈值，在 B1 体现为 `Memcpy DtoD`、在 B4 体现为
`elementwise_kernel`（kernel）。

### 2.2 证据链

1. `mlp_native/native.cpp:49`：fc_out 原生路径显式 `y.copy_(b_.expand(shape))` 后以
   `beta=1` 调 `rocblas_sgemm`——bias 预写是**每次调用一个独立设备活动**（27 次/步）。
2. `docs/analysis/copy-attribution/REPORT.md §2`（直接 trace 证据，旧 addmm 路径）：
   bias 广播在 **B1 为 385 个 `Memcpy DtoD`、B8 为 440 个 `elementwise_kernel`**；B1 单行
   （M=1）走 memcpy、多行（M≥4/8）走逐元素广播 kernel。
3. `docs/analysis/cross-module-gemm/DEPENDENCY_AUDIT.md`：fc_out 有 1536 元 bias、
   **out_proj 无 bias**、qkv 无 bias、fc_in bias 已改为独立 add（不再走 addmm beta=1）。
   `nn.Linear(vocab=32)` 的 **lm_head 有 32 元 bias**。
4. `reports/graph-gemm-attribution/REPORT.md`：fc_out beta=1 需额外 +8×B×1536 字节 bias 写、
   读一次 bias；lm_head 是每步 1 次的 32 元小输出。
5. 计数自洽：27（fc_out）+1（lm_head）= 28 = 差异；B1 剩余 1 个 DtoD、B4 唯一 1 个 DtoD，
   两 batch 都存在的这条 base DtoD **最可能是 `self._input.copy_(token)`（int64 token 拷贝）**，
   但缺 CSV 时标注为「未唯一确认」。

### 2.3 对 5 个子问题的回答

1. 差异来自 27×fc_out bias 预写 + 1×lm_head bias 广播（见上）。
2. 是 batch 触发不同实现路径：`b_.expand([1,n])`（单行）→ DtoD memcpy；`b_.expand([4,n])`（多行）→ 逐元素广播 kernel。
3. 不是「每层一次 DtoD→Kernel 替换」的泛化；是「bias 预写」这一个具体操作随 batch 改变形态。28≈27 层只是巧合线索，真实是 27+1（27 层 fc_out + 每步 1 次 lm_head）。
4. 与 contiguous/reshape/layout 无关：B1/B4 中 SDPA 输出的 `.contiguous()` 是两 batch 都存在、
   各自被计为 kernel 的**另一个**拷贝（见第 4 节，本候选消除它）。
5. 冗余可消除项见第 4 节；fc_out/lm_head 的 bias 预写若要消除，需换 beta=0 + 后置 bias add
   （kernel 数不变）或自定义 GEMM epilogue（超出范围），故不作为本轮候选。

---

## 3. 已有优化覆盖（避免重复开发）

| 已有分支/结论 | 覆盖内容 | 本轮是否重复 |
|---|---|---|
| `feat/graph-dataflow-fusion`（已 premerge） | joint RoPE + 直接 KV cache 写（去掉 index_copy_） | 否（作为控制点） |
| `feat/graph-cross-module-dataflow`（NO_GAIN，best 1.59%） | joined bias + GELU 融合（消 fc_in bias add） | 否 |
| `feat/fp32-residual-layernorm`（no-go） | residual + LayerNorm 融合 | 否 |
| 同分支 double-add（NO_GO，NaN sign） | 两个残差 add 融合 | 否 |
| `feat/graph-decode-attention`（NO_GAIN） | 独立 decode attention kernel | 否 |
| `feat/cross-module-gemm`（已集成） | joined QKV/fc_in 投影 | 否（继承） |

本轮候选「SDPA 输出 merge 的无拷贝 view」未在任何分支出现过。

---

## 4. 实现的融合候选（任务三）

**候选名 `decode-attention-merge-view`**（`graph_elementwise_fusion/solution.py`）。

- 变化：把 `out = out.transpose(1, 2).contiguous().view(batch, 1, self.width)` 换成
  `out = out.reshape(batch, 1, self.width)`。
- 理由：decode 步 SDPA 输出 `[B,16,1,96]` 连续；sequence 维=1，`transpose(1,2)` 是退化轴交换，
  `.contiguous()` 变成**恒等拷贝**。`reshape` 是位精确的零拷贝 view。
- 收益：每步消除 **27 个冗余 copy kernel**（direct_copy_kernel，形状 [B,1536]）。
- 安全性：**位精确**（numpy 实测 B∈{1,4,8} 时 `transpose(1,2).contiguous().view` ≡ `reshape`，
  见 `tools/check_graph_elementwise.py`）。若 SDPA 输出意外不连续，`reshape` 仍返回正确张量
  （会拷贝而非错位），正确性不依赖「连续」假设。
- 单变量：现有 Graph control → 仅此一项融合，不改 attention 算术/mask/scale/GEMM/RoPE/残差/prefill/Benchmark。

---

## 5. Token 一致性 / 6. DCU 快筛

- **均 `NOT_TESTED`**：本机无 SSH 到 DCU；未运行任何真实硬件测试，未伪造结果。
- 快筛计划（由 gate/screen 自动执行）：load1 B1/L32/G256、load2 B8/L32/G256、
  load3 B4/L32/G512、load4 B4/L512/G64；FP32 highest / TF32 disabled；完整 Token 一致性
  （四负载 4608/4608 + 请求隔离）；无收益即停，正向才进 ABBA。
- 数值预期：候选位精确，Token 一致率应与控制一致（100%）；最终以真实 gate 为准。

---

## 7. Commit SHA / 8. push / 9. 服务器命令

（commit/push 结果见本会话 git 记录；此处为服务器可直接执行命令）

```bash
cd /root/progen2-contest
git status && git branch --show-current && git fetch origin
base=/public/home/xdzs2026_b0651/results
work="$base/graph-elementwise-work-$(date +%Y%m%dT%H%M%S)"
git worktree add --detach "$work" origin/feat/graph-elementwise-fusion
cd "$work"
git rev-parse HEAD
if [ ! -e progen2 ]; then ln -s /root/progen2-contest/progen2 progen2; fi
bash tools/run_graph_elementwise_server.sh
# 读结果：cat "$out/review.json"; ls -lh "$out.tar"
```

`tools/run_graph_elementwise_server.sh` 会：链接模型资产 → 固定 native `.so`
（`progen_mlp_native_d9b8d6505cff`，SHA256 `a1efe2f9…`）→ 本地 check → gate → 四负载 screen →
正向才 ABBA → 打包 `<out>.tar`。

---

## 附：可继续的方向（未在本轮实现）

- 若「去 SDPA scale 独立 mul」被允许重验一致性：把 `1/√96` 折进 RoPE Q 输出、SDPA 传 `scale=1`，
  可尝试消除 27 个 scale mul——但会改变 FP32 舍入（`(q·s)@kᵀ` vs `(q@kᵀ)·s`），属数值风险路线。
- fc_out/lm_head bias 预写（28 个 DtoD/elementwise）的安全消除需自定义 GEMM epilogue，超出本轮。
