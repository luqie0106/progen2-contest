# ProGen2 FP32 Decode HIP Graph 独立实验 — Phase 0 / Phase 1 静态审查与子图选择

日期：2026-11-01
分支：`feat/hip-graph-decode`（基点 `origin/integration/fp32-optimized`）
范围：本文件只做 Phase 0（现有实现与 Graph 能力审查）与 Phase 1（最小可行图区域选择）。
**没有修改任何模型执行路径、权重、精度或生成逻辑。** 未在 DCU 上运行任何推理。

---

## 1. 分支、提交与工作区身份

| 项 | 值 |
|---|---|
| 新分支 | `feat/hip-graph-decode`（本地已创建并切换，tracking `origin/integration/fp32-optimized`） |
| 基点（integration 实际 HEAD） | `40c8d8c` — "Record original Baseline versus FP32 integration ABBA results" |
| 当前 HEAD | `40c8d8c`（与基点一致，尚未有新提交） |
| main / integration / MLP / FP32 Flash Attention 分支 | 未改动 |
| Worktree | 未使用（按本次要求，仅创建并切换 feature 分支） |
| 切换前工作区状态 | 干净（`feat/qkv-grouped` 上无未提交修改） |
| 切换后新出现的未跟踪目录 | `_incoming/`、`out/`（本地遗留产物，非本次改动；未清理、未提交、未强制切换） |

### Q/K Joint RoPE 是否已合入 integration

**已合入。** `origin/integration/fp32-optimized` 已包含：

- `rope_fp32_fused/`（FP32 融合 RoPE，单次 launch 的 Triton HIP 旋转 kernel，Q/K 各走同一 `apply_rotary_pos_emb` 替换路径）；
- `rope_fp32_fused_mlp/`（融合 RoPE + SDPA + 自定义 GELU 的组合入口，`MERGE_REVIEW.md` 记录了双父 merge）；
- 合并提交 `48777bc` "Merge MLP optimization into FP32 fused RoPE experiment"，后续 `0aeb598`（归档验证结果）、`40c8d8c`（ABBA 记录）。

因此本次不需要、也不应把任何 RoPE 实验再并入 integration；基点 `40c8d8c` 就是已验证的 FP32 优化组合。

---

## 2. 推理入口与执行链（静态审查）

### 2.1 入口

正式入口是 `submission/solution.py`（接口骨架）。可运行方案按继承链组织：

```
baseline.solution.Solution            # 模型加载 + generate() 主循环 + 动态 KV tuple
 └─ rope_cache.solution.Solution      # 模型级 RoPE 表缓存（replace fixed_pos_embedding）
     └─ rope_expanded.solution.Solution # 扩展表 + 逐算子 apply（CPU 自检对照）
         └─ rope_fp32_fused.solution.Solution   # 融合 RoPE（Triton 单 launch）
             └─ rope_fp32_fused_mlp.solution.Solution  # + SDPA(math) + 自定义 GELU
```

FP32 优化入口 = `rope_fp32_fused_mlp`（`PROGEN_ATTENTION_BACKEND=sdpa-math`、
`PROGEN_QKV_LAYOUT=native`、`PROGEN_MLP_VARIANT=custom-gelu`、`PROGEN_MLP_DTYPE=float32`）。
`rope_sdpa` 是其 SDPA 基类，默认 `sdpa-auto`，组合里固定为 `sdpa-math`。

### 2.2 自回归生成主循环（`baseline/solution.py` `generate`）

```python
with torch.inference_mode():
    for _ in range(max_new_tokens):
        outputs = self.model(input_ids=next_input, past_key_values=past_key_values,
                             use_cache=True, output_attentions=False,
                             output_hidden_states=False, return_dict=True)
        logits = outputs.logits[:, -1, :]                  # (B, vocab)
        restricted = logits.index_select(-1, self.allowed_ids)  # 仅 20 种氨基酸
        local_index = restricted.argmax(dim=-1)
        next_token = self.allowed_ids.index_select(0, local_index).unsqueeze(-1)
        past_key_values = outputs.past_key_values
        next_input = next_token
```

要点：

- **每个新 token 完整调用一次 27 层 `model.forward`**；`input_ids` 从 (B, L) 变为 (B, 1)。
- **KV 动态增长**：`past_key_values` 是 27 层 `(key, value)` tuple，每层 `torch.cat((past, new), dim=-2)` 生成**新张量、新地址、长度 +1**，每步整体替换。
- **循环内无同步点**：`argmax`/`index_select` 都在设备上异步返回，无 `.item()`/`.cpu()`；唯一的同步是末尾 `torch.cat(...).cpu().tolist()`。因此 decode 是「主机持续异步喂设备」的形态，主机逐算子提交是主要疑点（见 §3 与已有证据）。

### 2.3 27 层 Transformer Block（GPT-J 式并行 attention+MLP）

`ProGenBlock.forward`：

```python
residual = hidden_states
hidden_states = self.ln_1(hidden_states)          # LayerNorm，喂给 attention 和 mlp 共用
attn_output = self.attn(hidden_states, layer_past, ...)   # 动态 KV
mlp_output  = self.mlp(hidden_states)             # fc_in → gelu_new → fc_out → dropout
hidden_states = attn_output + mlp_output + residual
```

Attention 内（`ProGenAttention.forward`，运行时被补丁）：

```
qkv_proj → split(q/k/v) → split_heads → permute
  → RoPE(q_rot/k_rot, offset=past_len)   [融合 Triton kernel，offset 每步增长]
  → permute → cat(past_key, key) / cat(past_value, value)   [动态增长]
  → _attn = SDPA(math)                    [q_len=1, k_len=past_len+1]
  → merge_heads → out_proj → resid_dropout(p=0)
```

### 2.4 模型配置（`progen2/checkpoints/progen2-medium/config.json`）

| 字段 | 值 | 含义 |
|---|---:|---|
| n_embd | 1536 | 隐藏维 |
| n_head | 16 | 注意力头数 |
| head_dim | 96 | 1536/16 |
| rotary_dim | 48 | RoPE 旋转维（min(48, n_ctx//n_head)） |
| n_layer | 27 | Transformer 层数 |
| inner_dim | 6144 | 4×1536 |
| vocab_size | 32 | 词表（20 氨基酸 + 特殊 token） |
| n_positions / max_position_embeddings | 1024 | 位置上限 |
| activation | gelu_new | GELU 变体 |
| torch_dtype | float32 | 全程 FP32 |

### 2.5 Decode 步关键张量形状（batch B，seq=1）

| 张量 | 形状 | 每步是否变化 |
|---|---|---|
| hidden_states / 残差流 | (B, 1, 1536) | 值变、形状不变 |
| ln_1 输出 | (B, 1, 1536) | 形状不变 |
| qkv_proj 输出 | (B, 1, 4608) | 形状不变 |
| q/k/v（split_heads 后） | (B, 1, 16, 96) | 形状不变 |
| q_rot/k_rot（RoPE 输入） | (B, 1, 16, 48) | 形状不变 |
| RoPE offset | 标量 = past_len | **每步 +1** |
| key/value（permute 后） | (B, 16, 1, 96) | 形状不变 |
| KV cache（cat 后） | (B, 16, past_len+1, 96) | **长度/地址每步变** |
| SDPA q / k / v | (B,16,1,96)/(B,16,L+1,96)/(B,16,L+1,96) | **k/v 长度每步变** |
| out_proj 输出 | (B, 1, 1536) | 形状不变 |
| MLP fc_in 输出 | (B, 1, 6144) | 形状不变 |
| lm_head 输出 | (B, 1, 32) | 形状不变 |

---

## 3. 环境与 Graph 能力（静态判断 + 待设备验证）

目标环境（据 `rope_fp32_fused/RESULTS.md` 与 `docs/` 证据）：**PyTorch 2.4.1 + HIP 6.1.25065 /
DTK 25.04，厂商 Triton 3.0.0，gfx936（BW）**。设备名仍是 `cuda:0`，`torch.version.hip` 非空。

### 3.1 已知能力与约束

| 项 | 判断 | 依据 / 待验证 |
|---|---|---|
| `torch.cuda.CUDAGraph` / `torch.cuda.graph` 是否可用 | **API 存在于 PyTorch ROCm 2.4.1**，需在 DCU 实测 capture/replay | ROCm 官方支持 HIP Graph；PyTorch 通过同一 `torch.cuda` 前端暴露 |
| Graph Replay 是否可观测 | 仓库 Profiler 已识别 `hipGraphLaunch` / `cudaGraphLaunch` | `tools/profile_inference.py` `GRAPH_LAUNCH_APIS`、`tools/check_profile_inference.py`、`tools/check_cpu_hcu_timeline.py` |
| 能否复用现有归因工具确认 replay | **可以**：`tools/analyze_launch_overhead.py` 白名单已含 graph launch | 同上 |
| Triton kernel（融合 RoPE、GELU）capture | **理论可 capture，但必须预热**：首次 `_rotary_kernel[grid]` / `_gelu[(...)]` 触发 JIT 编译与模块加载，属主机侧工作；capture 期间不得发生 | `rope_fp32_fused/kernel.py`、`mlp_fusion/triton_gelu.py`（均无 autotune，固定 `num_warps/blocks`） |
| rocBLAS GEMM（Linear）capture | **理论可 capture，但必须预热 workspace**；capture 期间 Tensile 不得再分配 | 常规 CUDA/HIP graph 实践 |
| `torch.compile` reduce-overhead（已尝试） | 曾请求 HIP Graph，但被动态输入/存活 KV 输出跳过；compile-mlp 实测无端到端收益 | `torch_compile/README.md`、`torch_compile/evidence/8900jE-timing-review.md` |
| capture 期间非法操作 | 禁止：显式/隐式同步、CPU 读取（`.item()/.cpu()/.tolist()`）、autotune；内存分配（`empty`/`empty_like`/`cat`）在 capture 期间改走 graph 私有内存池（通常允许，但要求 shape 固定）——待 `probe_hip_graph.py` 实测确认 | PyTorch graph capture 通用约束 |

### 3.2 不能仅凭 API 名称断言的点（本次明确保留）

- 不能因为 `torch.cuda.CUDAGraph` 存在就认定当前模型可 capture —— 动态 KV `cat`、每步变化的 offset、Triton JIT、rocBLAS workspace 都需实测。
- 不能因为 capture 成功就认定 replay 已发生 —— 需用 §6 的 profiler/runtime 证据（`hipGraphLaunch` 计数）确认，不能只靠开关或日志文本。
- 本环境是 **HIP**，`cudaGraph*`/`hipGraph*` 命名差异不影响判定，但必须以设备实测为准。

---

## 4. Phase 0 兼容性矩阵

列含义：形状稳定性（每 decode token 的形状是否不变）；地址稳定性（张量数据指针是否可在
capture 中固定）；状态变化（跨 token 是否有动态状态）；Capture 风险；推荐程度。

| 子区域（decode，B×1） | 输入形状稳定性 | 地址稳定性 | 状态变化 | Capture 风险 | 推荐程度 |
|---|---|---|---|---|---|
| 词嵌入 wte | 稳定 (B,1,1536) | 权重静态；输出可预分配 | 仅 input_ids 值变 | 低（1 个 embedding lookup，不值得单独图） | 低 |
| LayerNorm ln_1 ×27 | 稳定 | 权重静态；输出可预分配 | 无 | 低（ATen native kernel） | 中（可并入更大静态区） |
| qkv_proj（GEMM）×27 | 稳定 (B,1,1536)→(B,1,4608) | 权重静态；输出可预分配 | 无 | 中（rocBLAS 需预热 workspace） | 中 |
| split_heads / permute / view ×27 | 稳定 | 纯元数据（无 kernel，仅 dispatch） | 无 | 低（只减 host dispatch，图内地址固定） | 低 |
| **融合 RoPE（q/k）×27** | 稳定 (B,1,16,48) | 表静态；输出当前 `torch.empty` 每次新地址 | **offset=past_len 每步 +1** | **高**：offset 是运行时标量，直接 capture 会把旧 offset 固化为常量；Triton 需预热、输出需预分配 | 中（可 capture，但必须把 offset 做成静态输入缓冲） |
| **KV cat ×27** | **动态** (B,16,L+1,96) | **每次 `torch.cat` 新分配、新地址** | 长度/地址每步变 | **高（阻断）**：输出 shape 每步增长，无法作为固定形状图 replay（与分配机制无关） | **不推荐（本阶段）** |
| **SDPA(math) ×27** | **动态**：k/v (B,16,L+1,96) | 依赖 cat 结果，地址每步变 | q_len=1、k_len 增长；prefill/decode `is_causal` 切换 | **高（阻断）**：k/v 长度每步变，无法作为固定形状图 replay | **不推荐（本阶段）** |
| merge_heads + out_proj ×27 | 稳定 (B,16,1,96)→(B,1,1536) | 权重静态；输出可预分配 | 无 | 中（merge 的 `contiguous` + GEMM；需预热） | 中 |
| **MLP（fc_in→GELU→fc_out→dropout）×27** | 稳定 (B,1,1536)→(B,1,6144)→(B,1,1536) | 权重静态；GELU 当前 `torch.empty_like` 每次新地址（需预分配输出） | 无 | **中**：2×rocBLAS GEMM + 1×Triton GELU，均需预热与预分配；无动态标量 | **高（首选）** |
| 残差相加 ×27 | 稳定 | 输出即下一层输入（fresh） | 无 | 低 | 中（可并入更大静态区） |
| ln_f | 稳定 | 静态 | 无 | 低 | 低（单 kernel） |
| lm_head（GEMM） | 稳定 (B,1,1536)→(B,1,32) | 权重静态；输出可预分配 | 无 | 中（需预热） | 低（单 kernel） |
| 生成循环 argmax/index_select | 稳定 (B,32) | 设备端异步 | 仅 next_token 值变 | 低（可留在 eager，也可 capture，收益小） | 低 |

**矩阵结论：**

1. 整个 decode step 无法作为单一固定形状图 capture，因为 **KV cat + SDPA 的 key/value 长度与地址每 token 变化**（`torch.cat` 每次新分配）。
2. **MLP 是最大、最干净的静态区**：形状/权重/地址（配合预分配）均可稳定，无动态 offset/mask/length，且每 token 重复 27 次（约 2 GEMM + 1 Triton kernel ×27 ≈ 81 个 kernel launch/token 可摊薄 replay 开销）。
3. 融合 RoPE 形状静态但带**动态 offset**，若 capture 必须把 offset 处理成静态输入缓冲（否则会把第一个 token 的 offset 固化），风险高于 MLP，留作第二候选。
4. qkv_proj / out_proj / LayerNorm 形状静态，但单个规模小；建议作为「静态 spine」的扩展项，而非首个原型。

---

## 5. Phase 1 子图选择

### 5.1 候选评估

| 候选 | 定义 | 可行性 | 结论 |
|---|---|---|---|
| **A（选定）** | 单个 Transformer Block 内不依赖动态 KV 长度的静态区 = **27 层 MLP（fc_in → custom GELU → fc_out → dropout）** | 形状 (B,1,1536)→(B,1,6144)→(B,1,1536) 稳定；权重静态；无 offset/mask/length 依赖 | **首选** |
| B | 单层/少量连续层的固定形状 decode 子图 | 受 KV cat + SDPA 动态长度/地址阻断，需 KV 连续性改造 | 本阶段不做 |
| C | 完整 decode step | 同上，且叠加 prefill/decode 形状切换 | 仅作后续研究目标 |

### 5.2 为什么选 A（MLP），而不是整个模型 / 单层 / 完整 decode

1. **Capture/Replay 约束最清晰**：MLP 不触碰动态 KV 长度、不触碰动态 RoPE offset、不触碰 prefill/decode 的 `is_causal` 切换；只需解决「输入/输出静态缓冲 + GEMM/Triton 预热」这一组通用问题。
2. **每个 token 重复 27 次**：27 层 MLP 每层 2 次 GEMM + 1 次 Triton GELU，每 decode token 约 81 个 kernel launch，足够摊薄一次 `hipGraphLaunch` 与输入拷贝的开销。
3. **有明确的 host 提交收益路径**：已有证据（`docs/KERNEL_LAUNCH_FINDINGS.md`、`docs/CPU_HCU_B1_FINDINGS.md`）表明 decode 的瓶颈在主机逐算子提交/Dispatcher/Launch，而不是把空档当成可回收设备时间；graph replay 把 81 次 eager 提交合并为 1 次 replay，直接作用在已观察到的提交链上。
4. **不依赖不断变化的地址**：配合预分配静态 I/O 缓冲，权重地址固定，无需改 KV。
5. **不引入复杂状态重置与额外 Copy**：MLP 输出直接参与残差相加，语义与原 `ProGenMLP.forward` 完全一致；唯一的额外成本是「ln_1 输出 → 静态输入缓冲」的一次设备内拷贝（见 §5.4，已计入风险）。
6. **不改变 FP32 数学**：GEMM 与 `fused_gelu`（`enable_fp_fusion=False`，无 FMA 收缩）都保持原运算，不引入低精度。
7. **容易保留独立 Eager 对照**：原 `ProGenMLP.forward` 作为对照路径原样保留，开关 `PROGEN_HIP_GRAPH=0/1` 即可切换。

### 5.3 为什么不直接 graph 化整个模型

- 完整 decode 的 KV `cat` 与 SDPA key/value 长度每 token 增长，capture 成固定形状图会**复用错误的 KV 长度/地址**，直接违反「Graph 不支持的形状必须安全退回 Eager」与「图内固定 offset/mask 复用错误」两条红线。
- 要做完整 decode graph，必须先改造 KV 为固定预分配缓冲 + 显式长度输入（KV 连续性），而该方向此前已有独立实验且**完整生成无测量收益**（`docs/CPU_HCU_B1_FINDINGS.md` 明确「不恢复 KV 连续性实验」）。因此把第一次原型压在动态 KV 上风险最高。

### 5.4 首版原型（Phase 2 预告，本文件不实现）关键设计约束

以下仅为「选 A 之后」的落地约束清单，供下一阶段实现时逐条落实，**今天不写代码**：

- 开关 `PROGEN_HIP_GRAPH=0/1`，默认 `0`（Eager 原样），`1` 才启用；保留独立 Eager 路径。
- 27 层 MLP 各持静态输入/输出缓冲（`torch.empty` 预分配，capture 前完成）；捕获一次（可 27 个图或一个含 27 组 I/O 的图）。
- Replay 前 `static_in.copy_(ln_1_out)`；replay 后把 `static_out` 交给残差相加。
- **Capture 前预热**：先跑若干 eager decode（或直接 warmup 一次 MLP），确保 rocBLAS workspace、Triton GELU kernel 已编译缓存；capture 期间无 `torch.empty`、无同步、无 `.item()`。
- GELU 输出缓冲预分配：`fused_gelu` 每步 `torch.empty_like` 在 capture 期间大概率由 graph 内存池处理（探针 `alloc_during_capture` 实测确认）；若实测报错，则改为写预分配输出。
- **禁止**：capture 时读取动态 CPU 标量；跨 shape 错误 replay；多请求复用错误状态；异步覆写破坏依赖。
- 形状不匹配（如 batch≠1 或 prefill 长度≠1）**安全退回 Eager**。

---

## 6. 最小服务器验证命令与预期产物

本地无 HIP 设备，无法实测 `torch.cuda.CUDAGraph` / Triton / rocBLAS 的 capture 行为。以下给出一组
**最小、只读、不加载模型权重**的设备能力探针，用于在 DCU 上确认「capture 可行、replay 真实发生、
数值一致、无非法分配」，**任何一步失败即停，不继续实现**。

> 注意：以下命令在服务器终端粘贴时，**多行命令会被 `\` 拆断**，请逐条单行执行，勿把屏幕内容贴回。

### 6.1 环境与 API 存在性（单行逐条）

```bash
cd /public/home/xdzs2026_b0651/progen2-contest
git fetch origin
git switch feat/hip-graph-decode
git pull --ff-only origin feat/hip-graph-decode
git rev-parse HEAD
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0), hasattr(torch.cuda, 'CUDAGraph'))"
```

**预期产物**：打印 torch 版本、HIP 版本、`True`、gfx936 设备名、`hasattr(...)==True`。

### 6.2 最小 capture/replay 数值与真实性探针（已新增 `tools/probe_hip_graph.py`，不加载模型）

`--scope primitive`（默认）在静态 I/O 缓冲上依次执行：

1. GEMM（`torch.matmul`）capture/replay，与同输入的直接 eager 调用逐位比对；
2. Triton 逐元素 kernel（预分配输出缓冲）capture/replay，与同 kernel 的直接 eager 启动逐位比对；
3. 诊断 `alloc_during_capture`：capture 内 `torch.empty_like` 是否由 graph 内存池处理；
4. 负对照 `sync_during_capture`：capture 内 `.item()` 必须抛 `RuntimeError`（证明 capture 真的生效）。

```bash
python -u tools/probe_hip_graph.py --device cuda:0 --output-root "$HOME/hip-graph-probe.XXXXXX"
```

**预期产物**：`result.json` 含 `env`（torch/hip/CUDAGraph API）、`probes.gemm` 与
`probes.triton` 的 `matches_eager`/`replay_deterministic`/`responds_to_input`/`replay_count`/`capture_s`、
`probes.alloc_during_capture.allocation_during_capture`、`probes.sync_during_capture.sync_during_capture`；
正探针三项布尔全 true，负对照为 `raised`，`status=passed`。

### 6.3 真实 MLP 子图的 capture 冒烟（不跑完整生成）

在确认 §6.2 通过后，用真实 `ProGenMLP` + `FusedNewGELU` 构造**一个**中等宽度的随机权重 MLP
（不加载 2.9G 模型权重），capture/replay 其完整 `fc_in → GELU → fc_out` 链，与 Eager 逐位比对
（仍属本地化数值，**不是**完整生成验收）：

```bash
python -u tools/probe_hip_graph.py --device cuda:0 --scope mlp --output-root "$HOME/hip-graph-mlp.XXXXXX"
```

**预期产物**：`result.json` 的 `probes.real_mlp` 中 `matches_eager`/`replay_deterministic`/
`responds_to_input` 全 true，`status=passed`；若 `FusedNewGELU` 的 `empty_like` 分配在 capture 期间
被 graph 内存池处理则无需重构，否则记录 `capture_failed` 与异常原因。

### 6.4 停止条件

出现任一情况即停，不继续 Phase 2 实现：

- capture 抛 `RuntimeError`（同步/CPU 读取）；或 `alloc_during_capture=raises` 且无法用预分配输出规避；
- replay 输出与 eager 非逐位一致；
- `torch.cuda.CUDAGraph` 不存在或 replay 未真实发生（profiler 计数无 `hipGraphLaunch`）；
- Triton kernel 或 rocBLAS GEMM 无法在 capture 内稳定执行；
- 额外的输入拷贝使 MLP 局部微基准无稳定收益。

---

## 7. 结论与下一步

1. **基点确认**：`feat/hip-graph-decode` 已从已验证的 `origin/integration/fp32-optimized`
   （`40c8d8c`）创建；Q/K Joint RoPE（FP32 融合 RoPE）已合入 integration，无需、不应再合并。
2. **Phase 0**：decode 的 KV cat + SDPA 因长度/地址每 token 变化而**不可**作为固定形状图 capture；
   其余大部分算子是静态形状，但 MLP 是最干净、规模最大、无动态标量的静态区。
3. **Phase 1 选定候选 A：27 层 MLP（fc_in → custom GELU → fc_out）**，理由见 §5.2；
   候选 B/C 因动态 KV 本阶段不做。
4. **今天不实现**：Phase 2+ 的代码、数值/状态验证、三级性能测试与正式 ABBA 均在服务器
   capture 能力经 §6 探针确认后另行推进。

最终状态判定（已更新）：**能力门槛 PASSED，数值门槛判为「逐位不可达，需 Token 一致率」**。
设备实测证据与判读见 §8。

---

## 8. 服务器探针实测结果（2026-11-01，gfx936 / BW）

### 8.1 环境与产物

- 环境：Torch 2.4.1 / HIP 6.1.25065 / 设备 `BW` / `cuda:0`；`cudagraph_class`、`graph_context`、
  `graphs_module` 均为 `true`。
- 探针：`tools/probe_hip_graph.py`；primitive 产物 `$HOME/hip-graph-probe/result.json`，
  mlp 产物 `$HOME/hip-graph-mlp/result.json`（服务器 `root` 下）。
- 运行分支为服务器主工作区当前分支 `feat/mlp-native-routing-overhead`（未切分支，仅用
  `git show origin/feat/hip-graph-decode:tools/probe_hip_graph.py > ...` 新增一个未跟踪文件）。

### 8.2 primitive 探针（全部 passed）

| 探针 | 关键字段 | 结果 |
|---|---|---|
| gemm | `graph_wrote_output` / `matches_eager` / `replay_deterministic` | true / true / true；8/8 逐位一致，`max_abs_diff=0` |
| triton | 同上 | true / true / true；8/8 逐位一致 |
| alloc_during_capture | `allocation_during_capture` | `handled_by_graph_pool` |
| sync_during_capture | `sync_during_capture` | `raised`（"operation not permitted when stream is capturing"） |

判读：rocBLAS GEMM 与 Triton HIP kernel 均被**真实 capture 并 replay**（NaN 哨兵被覆盖，
`graph_wrote_output=true`，排除空图假通过）；capture 期间 `torch.empty_like` 由 graph 私有
内存池处理；capture 期间 `.item()` 被正确阻断，证明 capture 确已生效。

### 8.3 mlp 探针（stage 2，真实 ProGenMLP + FusedNewGELU）

| 字段 | 值 | 含义 |
|---|---|---|
| `capture_works` | true | 真实 MLP 链捕获/回放机械成功 |
| `capture_s` | ≈ 0.116 s | 单次捕获耗时 |
| `graph_wrote_output` | true | replay 真实写输出（非空图） |
| `responds_to_input` | true | 不同输入产生不同输出 |
| `matches_eager` | false | 与 eager 非逐位一致 |
| replay vs eager `max_abs_diff` | ≈ 5.96e-8 ~ 1.19e-7 | **≈ 1 ULP** |
| `replay_deterministic` | false | 同输入两次 replay 也不同 |
| `eager_deterministic` | **false** | **eager 自身同输入两次即不同** |
| `eager_vs_eager_max_abs_diff` | ≈ 5.96e-8 | 与 replay vs eager 同量级 |

判读：

1. **capture 能力对真实 MLP 链成立**：无分配/同步错误，graph 真实写入输出并响应输入。
2. **逐位一致不可达，根因是 rocBLAS GEMM 自身非确定性**：eager 同输入两次运行已差 ≈1 ULP
   （`eager_deterministic=false`）；graph replay 与 eager 的差（≈5.96e-8~1.19e-7）与 eager
   自身差（≈5.96e-8）同量级，说明 **graph 未引入额外数值噪声**。
3. 因此验收不能走逐位，必须沿用 Token 一致率；与本仓库既有 FP32 结论一致（logits 自比较
   本就存在 ~1e-4~3.6e-4 的 run-to-run 波动）。
4. 先前出现的 `UserWarning: The CUDA Graph is empty` 已确认来自负对照（`.item()` 抛错导致空图，
   已静音），并非正探针空捕。

### 8.4 状态更新与 Phase 2 入口

- **Phase 0 能力门槛：PASSED** —— Graph API 可用、capture/replay 真实发生、rocBLAS GEMM 与
  Triton kernel 均可捕获、分配走 graph 池、同步被阻断。
- **数值门槛：逐位不可达（eager 本身非确定）**；Phase 3 数值验证以 Token 一致率为准，局部比较
  报告 ULP 级差值而非要求 bitwise。
- Phase 2 可进入：按 §5.4 实现 `PROGEN_HIP_GRAPH=0/1` 的 MLP 子图原型（默认 `0` 保持 Eager）。
  由于 §8.3 已排除「分配/同步/Triton/rocBLAS 不可捕获」这三类硬阻断，Phase 2 的主要风险转移到
  「输入拷贝开销 vs 摊薄收益」与「完整生成 Token 一致性」，而非 capture 本身。
