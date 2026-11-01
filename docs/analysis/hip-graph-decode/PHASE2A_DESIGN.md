# Phase 2A：单层 MLP 静态缓冲 Graph 最小性能筛选（设计 + 门槛）

日期：2026-11-01
分支：`feat/hip-graph-decode`（已合入 `integration/fp32-optimized@6587f9b`，合并提交 `168999d`；
当前 HEAD 以 `git rev-parse origin/feat/hip-graph-decode` 为准）
状态：**设计已定稿，实验未运行**；所有数字以 DCU 实测 `result.json` 为准。

---

## 0. 目标与边界

**唯一要回答的问题**：在真实 ProGenMLP（`fc_in → custom GELU → fc_out`）上，把输入拷进静态缓冲再
`hipGraphLaunch` replay，是否比现在的 3 次 eager kernel 提交更便宜？

**本阶段做**：

- 真实权重（checkpoint 的第 0 层 `transformer.h.0.mlp`），真实 `FusedNewGELU`；
- 只做 decode 形状：B1 `(1,1,1536)`、B8 `(8,1,1536)`；
- 四组对照：Eager / Eager+copy / Graph+copy / Graph 无输入更新；
- 记录 CPU wall、设备 kernel 时间、Runtime API 计数、ULP 分布、预热/捕获成本与缓冲区生命周期；
- 原始数据落盘，门槛在跑之前写死在本文件与脚本常量里。

**本阶段不做**（明确禁止）：

- 不写 `PROGEN_HIP_GRAPH` 开关，不改 `baseline/`、`submission/`、任何 27 层模型执行路径；
- 不做 27 层集成，不做 27 张图的组合，不做完整 generate / 正式 Benchmark；
- 不改 integration / main / 队友分支，不自动合并；
- 不引入低精度、不改 FP32 数学。

通过本阶段（PASS）才允许讨论 27 层；不通过立即 STOP。

---

## 1. 与当前仓库实现的一致性核对

| 事实 | 位置 / 证据 | 对 Phase 2A 的影响 |
|---|---|---|
| MLP 前向是 `fc_in → act → fc_out → dropout` | `progen2/models/progen/modeling_progen.py:236-241` | 图内固定 3 个 kernel |
| `resid_pdrop` 默认 0.0，checkpoint `config.json` 也未覆盖 | `progen2/models/progen/configuration_progen.py:38`；`progen2/checkpoints/progen2-medium/config.json` | `nn.Dropout(0.0)` 在 eval 下是恒等，不产生 kernel；故 3 个而不是 4 个 |
| MLP 输入是 `ln_1` 输出，输出与 attention 输出、残差相加 | `modeling_progen.py:262-275` | 层与层之间隔着 Attention；27 层**不能**合成一张连续图 |
| Attention 内部有动态 KV `torch.cat` 与变长 SDPA | `modeling_progen.py:199-203`、`:109-145` | 把 Attention 纳入图会违反固定形状前提；本阶段不碰 |
| `FusedNewGELU` 只允许 inference、FP32、contiguous CUDA/HIP 输入 | `mlp_fusion/gelu.py:21-34` | 必须 `torch.inference_mode()`；不能传非连续张量 |
| GELU 输出由 `torch.empty_like` 分配，单 Triton kernel，`enable_fp_fusion=False` | `mlp_fusion/triton_gelu.py:20-26` | capture 期间分配走 graph 池（§8.2 已实测 handled） |
| 当前 integration 入口链 | `qk_joint_rope → qkv_fp32_optimized → attention_rope_layout → rope_fp32_fused_mlp → …` | 所有候选都继承到同一个 `ProGenMLP` / custom GELU，Phase 2A 的 MLP 路径与入口取舍无关 |
| 集成基线已前进到 `6587f9b`（grouped QKV `11e27f8`、joint QK RoPE `677a2d8`） | `git ls-remote` + `git log --oneline 40c8d8c..6587f9b` | 报告 v1 的 `40c8d8c` 基线作废；本分支已在 `168999d` 合入 |
| capture/replay 能力已在 gfx936/BW 上实测 | `PHASE0_1.md` §8（primitive + 真实 MLP 探针） | 硬阻断（API/分配/同步/Triton/rocBLAS 不可捕获）已排除；剩下的是成本与数值 |

**一致性结论**：Phase 2A 脚本只 import 本分支的 `models.progen.modeling_progen.ProGenMLP`、
`mlp_fusion.gelu.FusedNewGELU` 和 checkpoint `config.json`；不 import 任何 Attention / RoPE / QKV 实验代码，
因此不受 `qkv_fp32_optimized`、`qk_joint_rope` 后续变化影响。

---

## 2. 实验设计

### 2.1 一个真实 MLP、两种 decode 形状

- 权重：`ProGenForCausalLM.from_pretrained(checkpoint)` 后取 `transformer.h[0].mlp`，其余权重释放；
- 形状：B1 `(1,1,1536)→(1,1,6144)→(1,1,1536)`，B8 `(8,1,1536)`；
- 输入分布：`torch.randn`（LayerNorm 输出近似 N(0,1)），每次 ULP 试验换一个输入；
- 每个 batch 单独 capture 一张图（图与形状绑定，不跨 shape replay）。

### 2.2 四组对照（每组一次“一层 MLP”调用）

| 组 | 调用 | 每次 host 调用 | 用途 |
|---|---|---|---|
| **G0 Eager** | `y = mlp(x)` | 3 × `hipLaunchKernel`（2 个 addmm + 1 个 Triton GELU；dropout 恒等） | 现状基准 |
| **G1 Eager+copy** | `static_in.copy_(x); y = mlp(static_in)` | 3 launch + 1 D2D copy | 把「输入拷贝」成本单独暴露；判断拷贝是否吃掉收益 |
| **G2 Graph+copy** | `static_in.copy_(x); graph.replay()` | 1 `hipGraphLaunch` + 1 copy | 真实集成方案的成本 |
| **G3 Graph 无输入更新** | `graph.replay()` | 1 `hipGraphLaunch` | replay 纯成本（下界）；若它都不比 G0 便宜，方案必败 |

G0/G1 每次调用都新建输出张量（真实 eager 行为）；G2/G3 复用捕获时生成的输出张量（graph 池内地址固定）。

### 2.3 为什么必须按“单层”判定

27 层 MLP 的真实账（`PHASE0_1.md` §5.5）：

```
eager:                81 次 kernel launch / token
每层一张图 + 拷贝:     27 次 graph launch + 27 次 D2D copy = 54 次 host 调用 / token
每层一张图 + 静态 LN:  27 次 graph launch（需要改 LayerNorm 输出路径，本阶段不做）
```

单层收益 `Δ = 3·L − (R + C)`。G2 对 G0 的比值就是 `(R+C)/(3L)` 的实测值；它决定 27 层是否可能为正。
若单层都不划算，27 层只会放大亏损，因此 Phase 2A 不进入集成。

### 2.4 B1 与 B8 都要过

B8 的 GEMM M=8，设备时间约为 B1 的 8 倍，host 提交占比下降；两个形状的结论可能不同。
PASS 要求 **B1 与 B8 同时满足**各自门槛（B1 更严），避免只用 host-bound 的 B1 得出结论。

---

## 3. 数值方法：逐算子定位 + ULP 分布

### 3.1 为什么不再用 `max_abs_diff`

v1 用 `max_abs_diff ≈ 5.96e-8` 与 eager 自身差“同量级”就断言 graph 不增加误差。问题：

1. 绝对误差与数值量级强相关，`5.96e-8` 在 |x|≈1 时约 1 ULP，在 |x|≈1e-3 时是几十 ULP；
2. 只比一个 max 值，没有分布，也没有检验 graph 分布是否超出 eager 自身分布；
3. 没有逐算子隔离，无法判断差异来自 GEMM、GELU 还是执行顺序。

### 3.2 ULP 定义

对 float32 的位模式做单调映射（负数按位取反，正数置符号位），两个数之间的距离为

```
ordered(x) = (bits(x) & 0x80000000) ? ~bits(x) & 0xFFFFFFFF : bits(x) | 0x80000000
ulp(a, b)  = |ordered(a) − ordered(b)|
```

`pure_ulp()` 在脚本里用纯 Python 实现并由 `--check` 自测（0 / 1 步 / 跨零 / NaN）。

### 3.3 三层数值证据

1. **逐算子重复性**（定位）：固定输入，`fc_in` / `GELU` / `fc_out` 各跑 16 次，报告是否逐位一致与 max ULP。
   只有先知道哪个算子自身不确定，才能解释整条 MLP 的差异。
2. **eager 自身对照**：固定输入，eager 整条 MLP 跑 16 次，与第一次比较，得到 ULP 分布（max / p99 / fraction>1）。
3. **graph 对照**：同一输入，replay 16 次（每次先填 NaN 哨兵），与 eager 参考比较，得到 graph ULP 分布。

**判定不是“graph 与 eager 相等”，而是“graph 的 ULP 分布不超出 eager 自身的对照包络”**：
`max_graph ≤ max(1, max_control)`、`p99_graph ≤ max(1, p99_control)`、
`fraction>1ULP_graph ≤ max(0.01, fraction_control + 0.01)`。

8 个不同输入重复整套流程，取最坏值；这样既覆盖不同数值区间，又避免单次采样的偶然性。

### 3.4 生命周期（缓冲区与状态）

- NaN 哨兵：每次 replay 前把输出填 NaN，replay 后必须全部有限（防空图/假通过）；
- 指针稳定：1000 次 replay 前后，`static_in` / `static_out` 的 `data_ptr()` 不变；
- 内存增长：1000 次 replay 后 `memory_allocated` 增长 ≤ 1 MiB；
- 重复请求：输入 A → 输出；输入 B → 输出必须不同；再回到 A → 与第一次 A 的 ULP 不超过对照包络；
- 交替执行：eager 与 graph 交替 50 次，graph 输出仍有限、与 eager 同一输入的结果在包络内；
- capture 后 eager：capture 完成后再跑 eager，输出有限且与捕获前参考在包络内。

---

## 4. 指标定义

| 指标 | 定义 | 采集方式 |
|---|---|---|
| `host_us_per_call` | 连续 N 次调用的主机提交时间 / N（不 sync，测提交速率） | `perf_counter` |
| `event_us_per_call` | 同一批调用的设备事件窗口 / N（含队列空隙） | `torch.cuda.Event` |
| `sync_us_per_call` | 从开始提交到设备全部完成的墙钟 / N | `perf_counter` + `synchronize` |
| `kernel_activity_us_per_call` | Profiler 设备活动（排除 memcpy/memset）总时长 / 调用次数 | `torch.profiler` |
| `kernel_launch_api_count` | `hipLaunchKernel` 等 host API 计数 | `key_averages()`，名字集合与 `tools/profile_inference.py` 一致 |
| `graph_launch_api_count` | `hipGraphLaunch` 计数 | 同上 |
| `memcpy_api_count` | `hipMemcpy*` 计数 | 同上 |
| `capture_s` | 单张图 capture 耗时 | `perf_counter` |
| ULP | §3.2 | `torch_ulp_stats()` |

**口径声明**：

- `host_us_per_call` 是主机提交速率，不是端到端延迟；它对应本实验要解决的 host 瓶颈；
- `event_us_per_call` 在 host 慢于设备时会包含队列空隙，不作为“纯设备时间”；
- 纯设备时间只认 `kernel_activity_us_per_call`（Profiler，同 kernel 同工作量）；
- 所有计时都不在 Profiler 打开时进行；Profiler 单独跑一遍只用于计数与设备时间。

---

## 5. 实验协议（可复算）

| 项 | 值 | 理由 |
|---|---|---|
| 预热 | 每个测量轮前 20 次 | rocBLAS workspace / Triton 已就绪 |
| 计时 | 每轮每组 200 次调用 | 摊平单次抖动 |
| 轮次 | 10 轮 | 每组 10 个 host 样本，可算中位数/IQR |
| 顺序 | 奇数轮 `G0→G1→G2→G3`，偶数轮反向 | 抵消时钟漂移与热漂移 |
| Profiler | 每组 20 次调用，单独执行 | 计数 + 设备 kernel 时间 |
| ULP | 8 个输入 × 每组 16 次 | 分布而非单点 |
| 生命周期 | 1000 次 replay | 内存/指针稳定性 |
| 种子 | `20261101` | 输入可复现 |
| 设备 | `cuda:0`（BW / gfx936） | 与探针一致 |
| 统计 | median、p25、p75、min、max、stdev；门槛用 median | 对离群值稳健 |

**原始数据**：`result.json` 保留每轮每组的三个 wall 指标、每次 ULP 试验的 max、逐算子结果、
Profiler 计数、capture/内存数据与门槛判定；不剔除任何样本。

---

## 6. PASS / FAIL 门槛（v2：pilot 后修订；最终口径见 `PHASE2A_V3.md`）

> **v2 修订（2026-11-01，pilot 之后、用户确认）**：pilot 实测发现四件事——
> (a) host 稳定 −46%、净 sync −20%；(b) `torch.cuda.CUDAGraph.replay()` 在 ROCm 上每次固定多
> 2 个「1 元素 int64 fill」kernel launch（C++ 内部，非 Python 可除，`--fill-trace` 证据）；
> (c) eager MLP 实测是 4（B1）/ 6（B8）个 kernel + 2 次 D2D memcpy，不是 v1 写的 3 个 kernel；
> (d) N2 原「max ULP」被近零元素主导（|ref|≈0.002 处即 36 ULP）。因此 P4 由「设备零退化」改为
> 「净延迟」，P5 按真实 launch 语义改，N2 改为 |ref|≥1e-3 的 ULP + 相对误差。P1–P3 阈值不变。

### 6.1 性能（v2）

| 编号 | 条件 | 含义 |
|---|---|---|
| **P1** | B1：`median(G2.host) ≤ 0.90 × median(G0.host)` | 拷贝+replay 比 eager 省 ≥10% host |
| **P2** | B8：`median(G2.host) ≤ 0.95 × median(G0.host)` | B8 省 ≥5% |
| **P3** | B1：`median(G3.host) ≤ 0.60 × median(G0.host)` | replay 纯成本明显低于 eager |
| **P4** | B1：`median(G2.sync) ≤ 0.90 × median(G0.sync)`；B8：`≤ 0.95 ×` | 净端到端（含设备侧 fill+copy 开销）更快 |
| **P5** | 两形状：`graph_launch == calls`，`kernel_launch ≤ 3/call`，且 `median(G3.sync) < 0.80 × median(G0.sync)` | replay 真实发生且非静默 eager 退回 |
| **P6** | 两形状：G0/G2 的 host `IQR/median ≤ 0.30` | 测量稳定 |
| P4d（仅报告） | 两形状：`kernel_activity(G2) / kernel_activity(G0)` | 设备侧 fill+copy 开销量级，不设门槛 |

### 6.2 数值（v2）

| 编号 | 条件 |
|---|---|
| **N1** | 每次 replay 覆盖 NaN 哨兵（输出全有限） |
| **N2** | 两形状（对 |ref|≥1e-3 的元素）：`max ULP ≤ max(1, control)`、`p99 ≤ max(1, control)`；全体 `fraction>1 ≤ max(0.01, control+0.01)`；`max 相对误差 ≤ max(1e-5, control)` |
| **N3** | 逐算子必须报告（`fc_in`/`GELU`/`fc_out` 是否逐位确定、max ULP）；不设通过值，但必须能解释 N2 |

### 6.3 生命周期

| 编号 | 条件 |
|---|---|
| **L1** | 哨兵被覆盖 |
| **L2** | `static_in` / `static_out` 指针在 1000 次 replay 前后不变 |
| **L3** | 设备内存增长 ≤ 1 MiB |
| **L4** | A→B→A：第二次 A 与第一次 A 的 ULP ≤ 对照包络；B 与 A 输出不同；eager/graph 交替 50 次正确 |
| **L5** | capture 后 eager 路径仍有限，且与捕获前参考在包络内 |

### 6.4 判定规则

- **PASS** = P1–P6、N1–N2、L1–L5 全部成立 → `PROCEED_TO_27_LAYER`（只表示“值得做 27 层原型”，
  不是性能结论，更不是比赛成绩）。
- **FAIL / STOP** = 任一条不成立 → `STOP`：
  - 不写 `PROGEN_HIP_GRAPH`、不做 27 层、不跑完整生成；
  - 在报告中记录哪条门槛失败、原始数值、以及“为什么 27 层不会更好”的推导（`Δ_token = 27·Δ_layer`）。
- **证据不足**（例如 Profiler 计数不可观测，但仍满足 fallback）→ 记为 `weak_runtime_api_unobserved`，
  只能在报告中写“未证明 replay”，不能写“已证明”。

---

## 7. 服务器命令（单行、逐条粘贴）

> 沿用前一轮的约定：**命令贴终端，结果贴回对话**；不要多行 `\` 续行，不要把屏幕 JSON 贴进终端。
> 服务器主工作区在队友分支，**不切分支**；用 worktree 检出我们自己的分支，权重目录只读引用主工作区。

### 7.1 准备（逐条）

```bash
cd /public/home/xdzs2026_b0651/progen2-contest
git fetch origin feat/hip-graph-decode:refs/remotes/origin/feat/hip-graph-decode
git rev-parse origin/feat/hip-graph-decode
test -d "$HOME/hipgraph-phase2a" && git worktree remove --force "$HOME/hipgraph-phase2a"
git worktree add --detach "$HOME/hipgraph-phase2a" origin/feat/hip-graph-decode
ls -la /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium
```

第 3 条应打印本次推送的 HEAD（即包含本文件的提交，可用 `git log -1 --format=%H` 对照）；第 6 条用于
确认权重文件（`pytorch_model.bin` 或 `model.safetensors`）确实在主工作区；若不在该路径，
把 `--model-dir` 换成实际目录。

### 7.2 运行

```bash
cd "$HOME/hipgraph-phase2a" && python -u tools/phase2a_mlp_graph_bench.py --model-dir /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium --output-root "$HOME/hip-graph-phase2a" --batches 1,8
```

默认 `--iters 200 --rounds 10 --warmup 20 --prof-iters 20 --ulp-runs 16 --ulp-trials 8 --op-runs 16 --lifecycle-replays 1000`。
脚本会打印 `BEGIN_PHASE2A_EVIDENCE` / `END_PHASE2A_EVIDENCE` 之间的紧凑证据块（含每组中位数、
Profiler 计数、ULP、生命周期、门槛结果）；**把这一段原样贴回对话**即可，完整数据在
`$HOME/hip-graph-phase2a/result.json`。

### 7.3 可选：先做 30 秒冒烟

先确认 capture 与四组路径能跑通，再跑正式参数：

```bash
cd "$HOME/hipgraph-phase2a" && python -u tools/phase2a_mlp_graph_bench.py --model-dir /public/home/xdzs2026_b0651/progen2-contest/progen2/checkpoints/progen2-medium --output-root "$HOME/hip-graph-phase2a-smoke" --batches 1 --iters 20 --rounds 2 --ulp-trials 2 --op-runs 4 --lifecycle-replays 50
```

冒烟通过（`status` 可以是 `failed`，只要没有异常、能看到四组数字）后再跑 7.2。

### 7.4 复算与清理

```bash
cd "$HOME/hipgraph-phase2a" && python tools/phase2a_mlp_graph_bench.py --check
python tools/phase2a_mlp_graph_bench.py --print-plan
```

`--check` 是不依赖 torch 的纯 Python 自检（ULP 定义 + 门槛判定）；`--print-plan` 打印调用次数表。
实验结束后如需清理：`git worktree remove --force "$HOME/hipgraph-phase2a"`（不删除主工作区）。

---

## 8. 产物与原始证据

```
$HOME/hip-graph-phase2a/result.json
```

关键结构：

| 字段 | 内容 |
|---|---|
| `env` / `git_commit` / `git_branch` / `git_status` | 运行身份（含 torch、HIP、设备名） |
| `model` | checkpoint 路径、层号、加载耗时、`fc_in.weight` 形状与 sha256 前缀 |
| `capture` | 每形状的 capture 耗时、捕获前后显存、静态 I/O 指针与输出形状 |
| `timing[shape][group]` | 每轮的 host / event / sync 三个 per-call 指标（原始） |
| `summary[shape][group]` | median / p25 / p75 / min / max / stdev |
| `profiler[shape][group]` | kernel launch / graph launch / memcpy 计数、设备活动计数与每调用时间 |
| `numerical[shape]` | control（eager-vs-eager）与 graph 的 ULP 聚合、每 trial 的 max、是否有限 |
| `per_op[shape]` | `fc_in` / `gelu` / `fc_out` 的逐位确定性与 max ULP |
| `lifecycle` | 哨兵、指针、内存、A→B→A、交替、capture 后 eager |
| `gates` / `gate_failures` / `status` / `decision` | 门槛与最终判定 |

报告时将把 `BEGIN_PHASE2A_EVIDENCE` 块原样引用，并注明 `result.json` 的路径与文件哈希；不修改原始数据。

---

## 9. STOP 规则与之后的路线

- Phase 2A 任一条 FAIL → **立即 STOP**：不写开关、不做 27 层、不跑完整生成、不合并。
- Phase 2A PASS → 才进入 Phase 2B/3：
  - 2B：27 张图、静态 `ln_1` 输出缓冲、`PROGEN_HIP_GRAPH=0/1`（默认 0），形状不匹配安全退回 Eager；
  - 3：完整生成 Token 一致率（不是逐位），四负载 ABBA；
  - 4：目标入口完整运行时的 `hipGraphLaunch` 计数（`tools/profile_inference.py` /
    `tools/analyze_launch_overhead.py`），确认 replay 真实发生；
  - 5：四负载正式计时，最终状态在 `PERFORMANCE_CANDIDATE` / `NO_MEASURABLE_GAIN` /
    `NUMERICAL_FAILURE` 中选一个。
- 无论 PASS/FAIL，本阶段只改本分支的 `docs/` 与 `tools/`，不改 integration/main/队友分支。
