# ProGen2 FP32 Decode HIP Graph 独立实验 — Phase 0 / Phase 1 静态审查与子图选择

日期：2026-11-01（v2 修订：同日审查后；v1 原文保留，修正处均带【v2 修订】标记）
分支：`feat/hip-graph-decode`；v1 基点 `40c8d8c`，v2 基点 `6587f9b`（合并提交 `168999d`）
范围：Phase 0（现有实现与 Graph 能力审查）与 Phase 1（最小可行图区域选择）。
**没有修改任何模型执行路径、权重、精度或生成逻辑。** 除 §8 的只读能力探针外，未运行推理；
完整生成与正式计时仍未进行。

> **v2 修订摘要（相对 v1）**
>
> 1. **收益模型修正（重要）**：27 层 MLP 之间存在 Attention/Residual 跨层依赖，**不能**在保持
>    原始 Eager Attention 的条件下合成一张连续图。每 token 的真实方案是 **27 次独立 replay
>    （每层一次）+ 27 次输入拷贝**，不是「81 次 kernel launch 合并成 1 次 replay」。v1 的
>    §4 结论 2、§5.2 第 2 条据此作废，改为 §5.5 的调用账与收益不等式。
> 2. **数值归因修正**：eager 自身不逐位确定是已测事实，但**根因尚未定位**；不能仅凭
>    「graph vs eager 的差 ≈ eager 自身的差」就断言根因是 rocBLAS GEMM 非确定性，也不能据此
>    认定 graph 不引入额外误差。v2 改为逐算子定位 + 正确 ULP 统计（§8.3、§8.4），验收口径
>    写成可复算的门槛（`PHASE2A_DESIGN.md` §6）。
> 3. **基线修正**：`integration/fp32-optimized` 已从 `40c8d8c` 前进到 `6587f9b`；grouped QKV
>    （`11e27f8`）与 Q/K Joint RoPE（`677a2d8`）均已合入。当前入口链是
>    `qk_joint_rope → qkv_fp32_optimized → attention_rope_layout → rope_fp32_fused_mlp`，
>    不是 v1 写的 `rope_fp32_fused_mlp`（§1）。
> 4. **真实性证据边界**：§8 的能力探针只证明「capture/replay 在这台机器上可发生」，**不等于**
>    目标 feature 分支的完整运行时里 replay 真实发生。v2 要求 Phase 2A 用 Profiler 计数
>    `hipGraphLaunch` 复核（§8.5、§9），完整运行时复核留到 Phase 4。
> 5. **下一步收敛为 Phase 2A**：单层真实 MLP 的四组最小性能筛选（Eager / Eager+copy /
>    Graph+copy / Graph 无输入更新），无稳定收益立即 STOP、不进入 27 层集成。设计、调用次数、
>    实验命令与 PASS/FAIL 门槛见 `PHASE2A_DESIGN.md`。
> 6. **Phase 2A 实测结果与审查材料**：pilot 证据、fill 定位、v2 协议与未决项见 `PHASE2A_RESULTS.md`。

---

## 1. 分支、提交与工作区身份

| 项 | 值 |
|---|---|
| 新分支 | `feat/hip-graph-decode`（tracking `origin/feat/hip-graph-decode`） |
| v1 基点（当时 integration HEAD） | `40c8d8c` — "Record original Baseline versus FP32 integration ABBA results" |
| v2 基点（2026-11-01 核对的 integration 实际 HEAD） | **`6587f9b`** — Revert "Document native MLP session review with original JSON and logs" |
| 当前 HEAD | 合并 `168999d` + 后续报告/脚本提交；具体哈希以 `git rev-parse origin/feat/hip-graph-decode` 为准 |
| 相对旧基点新增的 integration 关键提交 | `11e27f8`（grouped QKV 合并）、`677a2d8`（Q/K Joint RoPE 合并）、`8a0d526`/`bf92288`/`b717e71`/`91f387a`/`6587f9b`（证据归档与文档） |
| main / integration / MLP / 队友分支 | **均未修改**（只在本地分支合并、只读 `git show` 核对其内容） |
| Worktree | 本地未使用；服务器 Phase 2A 使用 `git worktree add --detach`，避免切换主工作区分支 |
| 切换前工作区状态 | 干净（`feat/qkv-grouped` 上无未提交修改） |
| 切换后新出现的未跟踪目录 | `_incoming/`、`out/`（本地遗留产物，非本次改动；未清理、未提交、未强制切换） |

**核对方法（可复算）**：`git ls-remote https://github.com/luqie0106/progen2-contest.git refs/heads/integration/fp32-optimized`
返回 `6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`；`git log --oneline 40c8d8c..origin/integration/fp32-optimized`
列出上述 55 个提交；`git diff --stat 40c8d8c..origin/integration/fp32-optimized` 显示 184 个文件变更。
v1 的「基点 = `40c8d8c`」只对应当时的会话时点，**不是**当前 integration 状态。

### 当前入口链（v2）

integration 现在的 FP32 候选入口不是单一目录，而是继承链（每个子类只替换一段）：

```
qk_joint_rope              # 默认 PROGEN_QK_JOINT_ROPE=1：Q/K 联合单 launch FP32 RoPE
 └─ qkv_fp32_optimized     # PROGEN_QKV_GROUPED=1：grouped QKV 行布局 + view-only head split
     └─ attention_rope_layout   # full-head RoPE 输出，无 post-RoPE cat
         └─ rope_fp32_fused_mlp # + SDPA(math) + custom GELU（本实验关心的 MLP）
             └─ rope_fp32_fused
                 └─ rope_expanded
                     └─ rope_sdpa
                         └─ baseline.solution.Solution
```

- `qkv_grouped` 是独立实验入口（只做 grouped QKV），**不是**当前集成入口；
- `qkv_fp32_optimized` 是 grouped QKV 合入后的对照/候选入口（`docs/analysis/qkv-fp32-optimized/REPORT.md`，
  相对 `attention_rope_layout` 累计下降 8.4504%，92,160/92,160 Token 一致）；
- `qk_joint_rope` 是随后合入的候选入口（`qk_joint_rope/README.md`：四负载均值下降 8.379%，
  92,160/92,160 Token 一致，`PERFORMANCE_CANDIDATE`，但「不等同于入口验收已通过」）。

**与本实验的关系**：不论用 `qkv_fp32_optimized` 还是 `qk_joint_rope` 作为外部对照，二者都继承到
`rope_fp32_fused_mlp`，因此 **MLP 的 eager 计算路径、custom GELU 与 `ProGenMLP.forward` 完全一致**；
grouped QKV / joint RoPE 只改变 Attention 侧，不改变本实验要替换的 MLP 子图。Phase 2A 因此可以
独立于这两个候选的取舍先做筛选。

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

> 【v2 修订】以上是 v1 时点（`40c8d8c`）的入口。当前 integration（`6587f9b`）在它之上又叠了
> `attention_rope_layout → qkv_fp32_optimized → qk_joint_rope`，完整链见 §1；本节描述的是这条链
> 下段的 MLP/RoPE/SDPA 组合，仍然成立。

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
2. **MLP 是最大、最干净的静态区**：形状/权重/地址（配合预分配）均可稳定，无动态 offset/mask/length，且每 token 重复 27 次（每层 2 GEMM + 1 Triton kernel，共 81 个 kernel launch/token）。
   【v2 修订】这 81 个 launch **不能**靠一次 replay 消掉：27 层之间存在 Attention/Residual 依赖，只能每层一张图、每 token 27 次 replay；真实调用账与收益不等式见 §5.5。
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
2. **每个 token 重复 27 次**：27 层 MLP 每层 2 次 GEMM + 1 次 Triton GELU，共 81 个 kernel launch/token。
   【v2 修订】能合并的只是**单个 Block 内**的 3 个 launch（每层 1 次 replay）；27 层因为 §5.3 的
   跨层依赖必须各自成图，所以每 token 是 **27 次 replay + 27 次输入拷贝**，不是 1 次 replay。
3. **有明确的 host 提交收益路径**：已有证据（`docs/KERNEL_LAUNCH_FINDINGS.md`、`docs/CPU_HCU_B1_FINDINGS.md`）表明 decode 的瓶颈在主机逐算子提交/Dispatcher/Launch，而不是把空档当成可回收设备时间。
   【v2 修订】因此收益必须逐层结算：只有当
   `T_replay + T_copy_in < 3 × T_launch_kernel`（单层）时，graph 才可能赢；
   原句「把 81 次 eager 提交合并为 1 次 replay」是把最理想情况（整块/整模型图）误写成了本阶段方案，已删除。
4. **不依赖不断变化的地址**：配合预分配静态 I/O 缓冲，权重地址固定，无需改 KV。
5. **不引入复杂状态重置与额外 Copy**：MLP 输出直接参与残差相加，语义与原 `ProGenMLP.forward` 完全一致；唯一的额外成本是「ln_1 输出 → 静态输入缓冲」的一次设备内拷贝（见 §5.4，已计入风险）。
6. **不改变 FP32 数学**：GEMM 与 `fused_gelu`（`enable_fp_fusion=False`，无 FMA 收缩）都保持原运算，不引入低精度。
7. **容易保留独立 Eager 对照**：原 `ProGenMLP.forward` 作为对照路径原样保留，开关 `PROGEN_HIP_GRAPH=0/1` 即可切换。

### 5.3 为什么不直接 graph 化整个模型

- 完整 decode 的 KV `cat` 与 SDPA key/value 长度每 token 增长，capture 成固定形状图会**复用错误的 KV 长度/地址**，直接违反「Graph 不支持的形状必须安全退回 Eager」与「图内固定 offset/mask 复用错误」两条红线。
- 要做完整 decode graph，必须先改造 KV 为固定预分配缓冲 + 显式长度输入（KV 连续性），而该方向此前已有独立实验且**完整生成无测量收益**（`docs/CPU_HCU_B1_FINDINGS.md` 明确「不恢复 KV 连续性实验」）。因此把第一次原型压在动态 KV 上风险最高。

### 5.4 首版原型（Phase 2 预告，本文件不实现）关键设计约束

以下仅为「选 A 之后」的落地约束清单，供下一阶段实现时逐条落实。本文件不实现；
Phase 2A 的单层筛选实现见 `tools/phase2a_mlp_graph_bench.py` 与 `PHASE2A_DESIGN.md`。

- 开关 `PROGEN_HIP_GRAPH=0/1`，默认 `0`（Eager 原样），`1` 才启用；保留独立 Eager 路径。
- 27 层 MLP 各持静态输入/输出缓冲（`torch.empty` 预分配，capture 前完成）；**每层一张图（27 张图）**。
  【v2 修订】不能合并成「一个含 27 组 I/O 的图」：层与层之间隔着 Attention 与残差相加，合并会把
  Attention 也带进图，超出本阶段边界（见 §5.5）。
- Replay 前 `static_in.copy_(ln_1_out)`；replay 后把 `static_out` 交给残差相加。
- **Capture 前预热**：先跑若干 eager decode（或直接 warmup 一次 MLP），确保 rocBLAS workspace、Triton GELU kernel 已编译缓存；capture 期间无 `torch.empty`、无同步、无 `.item()`。
- GELU 输出缓冲预分配：`fused_gelu` 每步 `torch.empty_like` 在 capture 期间大概率由 graph 内存池处理（探针 `alloc_during_capture` 实测确认）；若实测报错，则改为写预分配输出。
- **禁止**：capture 时读取动态 CPU 标量；跨 shape 错误 replay；多请求复用错误状态；异步覆写破坏依赖。
- 形状不匹配（如 batch≠1 或 prefill 长度≠1）**安全退回 Eager**。

### 5.5 每 token 的真实调用账（v2 实测修正）与收益判定

v1 的「81 个 kernel launch/token」和「一次 replay 吃掉 81 个提交」都是错误模型。实测（`tools/phase2a_mlp_graph_bench.py` 的 profiler 明细）为：

| 方案 | 每 token host 调用（MLP，27 层） | 说明 |
|---|---|---|
| Eager（现状） | **B1：4 kernel + 2 memcpy/层 = 162；B8：6 kernel/层 = 162** | 两个含 bias 的 addmm 各 1 个 Cijk GEMM，fc_out 另有 1 个 Cijk_S 归约，加 GELU = 4（B1）/6（B8）个 kernel；B1 再 2 次 DtoD memcpy |
| **每层一张图 + 输入拷贝（本阶段方案）** | **27 `hipGraphLaunch` + 54 fill kernel + 27 copy = 108** | `torch.cuda.CUDAGraph.replay()` 每次固定多 2 个「1 元素 int64 fill」launch（C++ 内部，非 Python 可除；`--fill-trace` 实证），图内 4 个 MLP kernel 不再逐 kernel 走 host launch |
| 每层一张图 + 静态 ln_1 输出（未做） | 27 graph + 54 fill = 81 | 仍需付 2 fill/回放；改 LayerNorm 输出路径，本阶段不做 |
| 整个 Block / 整个模型一张图（不可行） | — | 需把 Attention（动态 KV cat、变长 SDPA）纳入图 |

host 不是「launch 次数 × 单价」的线性结算：eager 每 kernel 提交 ≈45 µs（B1 实测 180 µs / 4），而
graph 路径 ≈ graph launch(~50 µs) + 2 fill(~11 µs) + copy(~10 µs) ≈ 75–100 µs；所以 host API 虽只从
162 降到 108，host 时间却降了约 46%（180→98 µs）。**收益判定不靠这个表，靠 §8.6 的 P1–P4 实测门槛**；
设备侧 fill+copy 开销按 P4d 单独报告。

---

## 6. 最小服务器验证命令与预期产物

> 【v2 注】§6 是 v1 的能力探针（已在服务器执行，结果见 §8）。Phase 2A **不要**再在服务器主工作区
> `git switch` 分支，改用 `git worktree add --detach`（`PHASE2A_DESIGN.md` §7）。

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

## 7. 结论与下一步（v2）

1. **基线（v2）**：v1 基点 `40c8d8c` 已过时；当前 integration HEAD 为 `6587f9b`，本地分支已在
   `168999d` 合入。integration 已含 grouped QKV（`11e27f8`）与 Q/K Joint RoPE（`677a2d8`），
   入口链见 §1；main / integration / 队友分支均未修改。
2. **Phase 0**：decode 的 KV cat + SDPA 因长度/地址每 token 变化而**不可**作为固定形状图 capture；
   其余大部分算子是静态形状，但 MLP 是最干净、规模最大、无动态标量的静态区。
3. **Phase 1 候选 A 仍是 27 层 MLP，但收益单位改为「每层」**【v2 修订】：每 token 27 次 replay +
   27 次输入拷贝（§5.5）；v1 的「81 次 kernel launch → 1 次 replay」不成立，已删除。
4. **Phase 2A 先做单层筛选**：真实权重单层 MLP、B1/B8 decode 形状、四组对照（Eager / Eager+copy /
   Graph+copy / Graph 无输入更新）；任何数值或生命周期失败，或 host 收益不达标，立即 STOP——
   不写 `PROGEN_HIP_GRAPH`、不做 27 层集成。设计与门槛见 `PHASE2A_DESIGN.md`。
5. **能力门槛 PASSED 的边界**【v2 修订】：只代表探针能 capture/replay 这台机器上的 GEMM/Triton/
   真实 MLP 链；**不**代表目标 feature 分支的完整运行时里 replay 真实发生。完整运行时复核留到
   Phase 4，用 `tools/profile_inference.py` / `tools/analyze_launch_overhead.py` 的
   `hipGraphLaunch` 计数确认（§8.5）。

**状态（v3）**：能力门槛 **PASSED（探针级）**；数值/性能门槛 **Phase 2A v3 正式复测 PASS**
（`decision=PROCEED_TO_27_LAYER`，全部门槛 true）。eager 非确定根因已定位到 `fc_out`（K=6144 的
`Cijk_S` 归约），graph 未引入额外误差（近零过滤后分布一致）。证据与逐项门槛见 `PHASE2A_RESULTS.md` §11
与 `PHASE2A_V3.md`；下一步 Phase 2B/3/4/5，本分支不自动实现 27 层、不合并、不跑完整生成。

---

## 8. 服务器探针实测结果（2026-11-01，gfx936 / BW）

### 8.1 环境与产物

- 环境：Torch 2.4.1 / HIP 6.1.25065 / 设备 `BW` / `cuda:0`；`cudagraph_class`、`graph_context`、
  `graphs_module` 均为 `true`。
- 探针：`tools/probe_hip_graph.py`；primitive 产物 `$HOME/hip-graph-probe/result.json`，
  mlp 产物 `$HOME/hip-graph-mlp/result.json`（服务器 `root` 下）。
- 运行分支为服务器主工作区当前分支 `feat/mlp-native-routing-overhead`（未切分支，仅用
  `git show origin/feat/hip-graph-decode:tools/probe_hip_graph.py > ...` 新增一个未跟踪文件）。
  **该探针不是 `feat/hip-graph-decode` 的完整运行时**，证据边界见 §8.5。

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

判读（v2 修订）：

1. **capture 能力对真实 MLP 链成立**：无分配/同步错误，graph 真实写入输出并响应输入。
2. **【撤回 v1 的根因断言】** `eager_deterministic=false` 是事实：eager 同输入两次已差 ≈1 ULP。
   但探针只测了**整条** MLP 链，没有逐算子隔离，因此：
   - **不能**断定差异来自 rocBLAS GEMM；Triton GELU、分配地址变化、异步执行顺序都未被排除；
   - **不能**用「graph vs eager 的差 ≈ eager 自身的差」证明「graph 不引入额外误差」：样本只有 8 次、
     单层、比较的是 `max_abs_diff` 而不是 ULP 分布，也没有做「graph 分布 vs eager 对照分布」的检验。
   v2 的处理：Phase 2A 分别对 `fc_in` / `GELU` / `fc_out` 做同输入重复性测试（逐算子定位），
   并报告 ULP 的 max / p99 / fraction>1 与 eager-vs-eager 对照分布比较（§8.4、`PHASE2A_DESIGN.md` §3）。
3. **【验收口径修正】** 逐位一致不可达是事实，但「Token 一致率」只在完整生成里成立；Phase 2A 是单层，
   不做 Token 一致率，改用「graph ULP 不超过 eager 自身对照包络」作为局部数值门槛。Token 一致率
   留到 Phase 3/5 的完整生成。
4. 先前出现的 `UserWarning: The CUDA Graph is empty` 已确认来自负对照（`.item()` 抛错导致空图，
   已静音），并非正探针空捕。

### 8.4 状态更新与 Phase 2 入口（v2）

- **Phase 0 能力门槛：PASSED（探针级）** —— Graph API 可用、capture/replay 真实发生、rocBLAS GEMM 与
  Triton kernel 均可捕获、分配走 graph 池、同步被阻断。
- **数值门槛：v1 把两件事混在了一起**【v2 修订】：
  - 「逐位不可达」= **事实**（eager 自身同输入两次即不同）；
  - 「根因是 rocBLAS GEMM / graph 不引入额外误差」= **未证明，已撤回**（§8.3 第 2 条）。
  Phase 2A 用逐算子定位 + ULP 分布重新判定；Phase 3/5 完整生成再以 Token 一致率为准。
- Phase 2A 可进入：先做单层真实 MLP 的四组筛选（`tools/phase2a_mlp_graph_bench.py`），
  通过后才按 §5.4 实现 `PROGEN_HIP_GRAPH=0/1` 的 27 层原型。§8.3 已排除「分配/同步/Triton/rocBLAS
  不可捕获」这三类硬阻断，Phase 2A 的主要风险是「输入拷贝 + replay 成本 vs 3 次 kernel launch」
  与公开运行时证据，而不是 capture 本身。
- **服务器约束**：主工作区仍在队友分支 `feat/mlp-native-routing-overhead`，Phase 2A **不得切分支**；
  用 `git worktree add --detach` 在独立目录检出 `origin/feat/hip-graph-decode`，只读引用主工作区的
  权重目录（命令见 `PHASE2A_DESIGN.md` §7）。

### 8.5 能力探针 ≠ 目标 feature 分支完整运行时（v2 新增）

§8.2/§8.3 的探针是在服务器主工作区当前分支上执行的（只 `git show` 出探针文件），它不是
`feat/hip-graph-decode` 的完整运行时，也没有 `qk_joint_rope` / `qkv_fp32_optimized` 入口。证据必须分级：

| 级别 | 能证明 | 不能证明 | 工具 | 阶段 |
|---|---|---|---|---|
| 能力 | API 存在；GEMM / Triton / 真实 MLP 链可 capture；分配走 graph 池；同步被阻断；replay 写输出 | 目标入口完整 generate 中 replay 真实发生；27 层图互不干扰 | `tools/probe_hip_graph.py` | 已完成（§8.2/8.3） |
| 子图 | 单层真实 MLP 的 replay 计数、四组 host/device 成本、ULP 分布、缓冲区生命周期 | 完整模型 27 层的叠加效果与 Token 一致率 | `tools/phase2a_mlp_graph_bench.py` | **Phase 2A** |
| 完整运行时 | 目标入口完整 generate 的 `hipGraphLaunch` 计数、四负载 ABBA、Token 一致率 | 跨机器/跨日稳定性 | `tools/profile_inference.py` + `tools/analyze_launch_overhead.py` | Phase 4/5 |

Phase 2A 的 P5 门槛要求 Profiler 观察到 `hipGraphLaunch == 调用次数`，且 `hipLaunchKernel` 最多只剩
输入拷贝；若该 Runtime API 计数不可观测，则退化为「0 次 kernel launch + 设备活动 ≥ 3×调用」并标注
`weak_runtime_api_unobserved`，**不得**写成「已证明 replay」。

### 8.6 Phase 2A 门槛摘要（v2）

> 【v2 修订】pilot 后按用户确认，P4 改为净延迟、P5 按真实 launch 语义、N2 改为近零过滤 ULP+相对误差；
> 设备侧固定 replay 开销（2×1 元素 int64 fill + 输入拷贝）单独报告（P4d）。完整依据见
> `PHASE2A_DESIGN.md` §6。PASS 需同时满足（B1/B8）：

| 组 | 判定 |
|---|---|
| P1 | B1：`median(host, G2 Graph+copy) ≤ 0.90 × median(host, G0 Eager)` |
| P2 | B8：`median(host, G2) ≤ 0.95 × median(host, G0)` |
| P3 | B1：`median(host, G3 replay-only) ≤ 0.60 × median(host, G0)` |
| P4 | B1：`median(sync, G2) ≤ 0.90 × median(sync, G0)`；B8：`≤ 0.95 ×`（净端到端） |
| P5 | 两形状：`hipGraphLaunch == calls`、`hipLaunchKernel ≤ 3/call`、`median(sync, G3) < 0.80 × median(sync, G0)` |
| P6 | 两形状：G0/G2 的 host IQR/median ≤ 0.30（测量稳定） |
| P4d | 仅报告：`kernel_activity(G2)/kernel_activity(G0)`（设备侧 fill+copy 开销） |
| N1/N2 | replay 覆盖 NaN 哨兵；对 |ref|≥1e-3：ULP max/p99 ≤ max(1, control)，fraction>1 ≤ control+0.01，max 相对误差 ≤ max(1e-5, control) |
| L1–L5 | 指针稳定；1000 次 replay 设备内存增长 ≤ 1 MiB；A→B→A 与 eager/graph 交替正确；capture 后 eager 仍有限 |

任一数值/生命周期门槛失败，或 P1/P2 不成立，或 P3 显示 replay 本身不比 eager 便宜，
则 **STOP**：不写 `PROGEN_HIP_GRAPH`、不做 27 层集成、不跑完整生成基准。
