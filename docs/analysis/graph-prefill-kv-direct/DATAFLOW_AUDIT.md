# DATAFLOW_AUDIT — Prefill/Decode 静态 KV 数据流审计（Phase 1）

> 状态：**静态审计（代码 + 文档）已完成；DCU 快筛已实测（copy=2.38ms / copy_share=0.34%，见 MEASUREMENT.md）。**
> 冻结基线：`8eeab99b9ab9ba919e8bb9ece155f9de9e4dc266`（`exp/full-step-graph-premerge`，lcr 签发 MERGE_ACCEPT 的冻结源）。
> worktree：`D:/ProGen2_contest/.worktrees/graph-prefill-kv-direct`，分支 `feat/graph-prefill-kv-direct`。
> 审计对象：`full_step_graph/solution.py`、`progen2/models/progen/modeling_progen.py`、`tools/benchmark_inference.py`、官方文档。

---

## 0. 结论速览

| 审计项 | 结论 |
|---|---|
| Prefill→Decode 二次复制 | **存在**：Prefill 产出 `past_key_values`（27 层 × k/v），逐层 `copy_` 进静态 KV；`del result` 后临时份释放。**这段 copy 在官方计时内。** |
| KV 全量清零是否在计时内 | **不在**：`_clear()` 由 `reset()` 触发，官方 benchmark 在计时前调用 `reset()`。生成计时内只做「清空后置 True」的 scalar/短掩码写。 |
| 额外布局转换 | Prefill 的 KV 是 **permute 非连续视图**，`copy_` 本身就是「连续化」物化；此外模型内部还有 RoPE cat（54/p次）、SDPA QKV 连续化（81/p次）、`_merge_heads`（27/p次），均为基座既有成本、非本次目标。 |
| Graph 内重复状态维护 | **无**：`_step` 每层 KV 写一次（`index_copy_`）读一次（SDPA）。 |
| 计时内已定位的 KV 数据移动 | **Prefill copy（54 次）**；其余要么在计时外（清零），要么是基座固有成本（RoPE cat / SDPA 连续化未单独归因，故不称「唯一」）。 |

**核心判断（已实测确认量级）**：任务的两个优化候选里，
- **候选二（减少清零范围）对官方计时无收益**——清零已在计时外，缩它不改变正式耗时，只影响「调用方漏 reset」的防御路径；
- **候选一（Prefill 直接写静态 KV）是计时内已定位的 KV 冗余**；可能需要改模型前向（RoPE `cat` + `permute` 直接落到目标 buffer），「是否需大改」尚未做最小侵入方案比较；其「纯消除 copy」的局部收益上限 = copy 本身实测成本。

---

## 1. 官方计时与接口口径（审计项 1）

权威来源是 benchmark 代码与官方文档，交叉一致：

- `tools/benchmark_inference.py` L113–124：**计时器只包住 `solution.generate(...)`**；`solution.reset()` 在计时前、每次 warmup 和每次测量前调用（L102–103、L114–115），`contest.synchronize` 也在计时前（L116）。
- `docs/INTERFACE.md`：
  - L61「计时覆盖生成并返回全部规定结果的过程」；
  - L71「每次 generate() 必须独立计算本次输入，不能复用上一请求的生成结果或输入相关 KV Cache」；
  - L75「reset() 是可选方法…测试器会在每次预热或生成调用前执行它…即使没有 reset()，generate() 本身也必须保证请求独立」。
- `docs/BASELINE.md` L96：一次计时覆盖「Tokenizer、输入构造、传输、**Prefill**、Decode、输出字符串转换、必要同步」；「模型加载、离线编译、统一预热、结果校验、写盘**不计时**」。

**结论**：计时内 = Prefill（含 KV 产出与 copy）+ Decode + 输出转换 + 同步；计时外 = 加载/编译/预热/reset/校验/写盘。**KV 清零属于 reset，在计时外。**

---

## 2. 现状数据流总览

```
generate() 计时内
├─ _allocate(batch, length+count)      # 静态 KV 按 (batch,capacity) 惰性分配，同 key 直接复用
├─ if not self._clean: self.reset()     # 防御：仅当调用方漏 reset 时触发（官方 benchmark 不触发）
├─ _capture()                           # 仅首请求、count>1 时；计时外预热通常已捕获
├─ result = self.model(input_ids=current, use_cache=True)   # Prefill：基座原 forward
│     └─ past_key_values = 27×(k,v)，k/v 为 permute 非连续视图 (B,H,L,D)
├─ for layer,(k,v):                     # ← 二次复制（审计核心）
│     self._keys[layer][:,:,:L].copy_(k)
│     self._values[layer][:,:,:L].copy_(v)
├─ 首 token / visible[:L]=True / position=L / counter=1
├─ del result                           # 释放临时 past_key_values
└─ for _ in range(count-1): self._graph.replay()   # Decode：每步 index_copy_ 写 1 位置

计时外（reset，官方 benchmark 每次测量前调用）
└─ reset() → _clear()
      for t in (*self._keys,*self._values): t.zero_()   # 全量清零
      visible/input/position/counter/tokens/decode_logits 清零
```

---

## 3. Prefill KV 布局（审计项 2）

来源 `modeling_progen.py` `ProGenAttention.forward` L157–208：

- `qkv_proj` → `reshape(+mp_num)` → `split` → `_split_heads` 得 `query/key/value` 为 `(B, L, H, D)`（`D=96`）。
- RoPE：`key = cat([k_rot, k_pass], dim=-1)`（`k_rot=48`）→ `(B,L,H,D)` 连续；
- `key = key.permute(0,2,1,3)` → `(B,H,L,D)` **非连续视图**；`value` 同样 `permute` 成 `(B,H,L,D)` 非连续。
- Prefill 无 `layer_past`，故 `present = (key, value)` 直接返回这两个**非连续视图**。

**结论**：Prefill KV 布局 = `(B,H,L,D)`（heads-first），与静态 buffer 同序；但它是 **permute 非连续视图**，不是新分配的连续张量。

## 4. Decode KV 布局（审计项 3）

来源 `full_step_graph/solution.py`：

- `_allocate`（L79–95）：`self._keys/_values = [torch.zeros((batch,heads,capacity,head_width)) ...]`，**连续**、固定地址、按 `(batch,capacity)` 复用（L82 `if self._key==key:return`）。
- `_step`（L97–130）：每层 `self._keys[layer].index_copy_(2,index,k)`（写新 token 的 1 个位置），随后 `F.scaled_dot_product_attention(q, self._keys[layer], self._values[layer], attn_mask=self._visible, is_causal=False)`。
- 地址稳定性：`diagnostics()` 返回 `kv_pointers`；capture 后 buffer 不重分配（同 key 复用）。

**结论**：Decode KV = `(B,H,capacity,D)` 连续静态 buffer，heads-first，与 Prefill 布局同序 → copy 为同形 `copy_`，无布局重排。

## 5. Prefill→Decode Copy 成本（审计项 4）— 已实测（copy=2.38ms，见 MEASUREMENT.md）

Copy = 54 次（27 层 × k/v）`(B,H,L,D)`，源非连续、目标连续。字节量（`head_width=96`，FP32）：

| 配置 | L | C=L+count | B | copy 字节 | 清零字节 |
|---|---|---|---|---|---|
| **B4/P512/G64** | 512 | 576 | 4 | **679 MB** | 764 MB |
| B1/P32/G256 | 32 | 288 | 1 | 11 MB | 96 MB |
| B8/P32/G256 | 32 | 288 | 8 | 85 MB | 764 MB |
| B4/P32/G512 | 32 | 544 | 4 | 43 MB | 722 MB |

- 上表字节量是**十进制 MB 估算值**，仅作量级参考，非正式带宽依据；正式值应取真实 tensor 的 `numel() × element_size()`。
- copy 实际搬动 ≈ 2×（读源 + 写目标），B4/P512 约 1.36 GB（估算）。
- **已实测**（load4 B4/P512/G64，HIP Event）：copy = 2.38 ms，copy_share = 0.34%（见 `MEASUREMENT.md`）。

## 6. 额外布局转换（审计项 5）

除 54 次 copy 外，Prefill 阶段模型内部（基座固有、非本任务改动）：

| 转换 | 次数/次请求 | 是否本任务目标 |
|---|---|---|
| RoPE `cat`（k_rot/k_pass） | 54 | 否（基座） |
| SDPA Math Q/K/V 连续化 | 81 | 否（基座） |
| `_merge_heads().contiguous()` | 27 | 否（基座） |

历史 `docs/analysis/copy-attribution/REPORT.md` 针对的是**上一代动态 KV**（`torch.cat` 增长，decode 378 次 cat、10.3ms），full_step_graph 已用静态 buffer + `index_copy_` 取代了那部分；本审计针对的是**剩下的 54 次 prefill copy**。

## 7. KV 全量清零是否在计时内（审计项 6）

**不在。** 证据链：

1. `full_step_graph/solution.py` `_clear()`（L60–68）做全量 `zero_()`；由 `reset()`（L70–77）调用。
2. `generate()` 内仅 `if not self._clean: self.reset()`（L166）——官方 benchmark 每次测量前已外部调用 `reset()`（L114–115），故 `_clean=True`，**该分支不触发**。
3. 官方计时（`benchmark_inference.py` L121–124）只包 `generate()`，`reset()` 在计时前。

**因此：全量清零在官方计时之外，优化清零范围对官方计时无收益。** 计时内的 KV 相关写只有：`_visible[:L].fill_(True)`、`position.fill_(L)`、`counter.fill_(1)`（scalar/短掩码，可忽略）与 decode 每步 1 位置的 `index_copy_`（必要）。

> 约束核对：「不允许将请求外 reset 的开销错误计入正式生成耗时」——当前实现**正确**，清零在 reset（计时外），未混入生成计时。

## 8. Graph 内重复缓存状态维护（审计项 7）

`_step()`（L97–130）内 KV 相关：每层 `index_copy_`（写）→ SDPA（读）各一次；`_visible`/`_position`/`_counter` 各更新一次。**无重复维护。** 静态 buffer 地址在 capture 后不变，`index_copy_` 原地写，无额外 `cat`/分配。

## 9. CPU 调度 / 设备复制 / 显存写入（审计项 8）— 待实测

静态判断：54 次 copy 是 **设备侧 D2D 显存写**（源/目标均 device tensor），无 H2D/D2H、无 CPU 数据搬动；CPU 侧只有循环调度开销（27 次迭代的 Python for 循环）。精确拆分（CPU 调度 vs copy kernel vs 显存写带宽）需 DCU profiler 实测。

---

## 10. 初步结论与分叉

### 候选二（减少清零范围）：**对官方计时无收益**
清零在 reset（计时外）。除非存在「调用方漏 reset」会被官方评分路径命中的证据，否则不应投入。即便要动，唯一收益是防御路径的鲁棒性/正确性，而非计时。

### 候选一（Prefill 直接写静态 KV）：唯一计时内 KV 冗余
- 收益上限 = 54 次 copy 的实测成本（B4/P512 估算 ~0.5–1.0ms，需实测）。
- 代价：Prefill 的 `present` 是 permute 非连续视图，要「直接写静态 KV」必须在 `ProGenAttention.forward` 里让 RoPE `cat`+`permute` 直接落到 `(B,H,L,D)` 连续目标 buffer（或提供目标 buffer 的写出路径），属**模型前向改动**，且要保证 `_attn` 仍用同一份 key/value（不改变数学）。
- 这触碰任务红线「不改变 Attention 数学语义 / 不改变模型权重 / 不改 token 选择」。可行但不 trivial。

### 决策闸门
按 `METHODOLOGY.md`：**先实测 copy 成本（审计项 4）→ 算增益上界 → 对照前置阈值**。若 copy < 1% 端到端（尤其 B4/P512 是 priority），按任务止损条款「Prefill KV 复制本身耗时很低则停止」，给出 `DECISION = 不重写 forward`；若 copy 显著且 direct-write 改动小，再进 Phase 2 原型。

---

## 11. 待办（进入下一轮）

1. [x] DCU 实测 54 次 copy 的 GPU 侧耗时（审计项 4）：load4 B4/P512/G64 = 2.38ms（见 MEASUREMENT.md）。
2. [x] 同轮记录总生成耗时，得 copy 占比 → copy_share = 0.34%（见 MEASUREMENT.md）。
3. [ ] 若 copy 占比 ≥ 阈值：评估 direct-write 可行性（改 `ProGenAttention.forward` 的最小侵入方案）→ 写 `DESIGN.md`；否则写 `DECISION.md` 停。
4. [ ] 确认无「调用方漏 reset」进入官方评分路径的证据，作为候选二的处理依据。
