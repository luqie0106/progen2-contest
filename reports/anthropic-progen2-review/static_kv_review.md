# P0-A：Static KV Cache 源码审查

## 判断

**Need More Evidence**。**No-Go：以“Anthropic 提供了不同的零拷贝 KV 更新方式”为理由重做或直接移植。** 两套核心方案高度相似；没有 DCU 当前集成版本的静态 KV A/B 证据。现有无稳定收益能由“减少字节但不减少逐层更新提交”部分解释，不能锁定唯一根因。

以下 A/C/H/N 编号见 [evidence_index.md](evidence_index.md)，各编号含固定提交、文件和行号。

## 一、Anthropic 真实调用链

`progen2_opt.api.load(route='sample')` → `generate.load` → `progen2_decode.load` → `kit_t1.install(level='t3s')` 替换 `ProGenAttention.forward`。请求经 `generate.sample` → `Handle.unit` → `ensure_slots(B,L)` → `allocate`，然后 stock `sample.sample` → shadow `generate_exact` → 模型 → `attn_forward_static` → `_static_kv` → 原 `_attn`。对应 A1–A7。

**Confirmed：分配与生命周期。** 全局 `S.kv[(id(attn),B)]` 每层、每个 batch size 独立保留 K/V。`_static_kv` 首次 `torch.zeros`；不是每 token 清零。容量为 `S.max_slots`；`allocate` 通过一次单 token prefill 和一次 decode 提前触发各层分配/预热，随后显式 `cuda.synchronize()`。该预热是外部项目真实实现的一部分，本轮没有执行。`allocate` 幂等，已有 sanity 槽可被采用。

容量采用 256/512/1024/2048 最小覆盖桶、上限 n_positions；更长请求由 `Handle.resize` 释放所有 batch 槽、清 rotary 表并重新 install。不是原位扩容保留旧请求。`ensure_slots` 按 free+allocator unused−4%总显存检查；必要时释放闲置 batch（保留1及本次B），仍不足则具名失败，无 stock 回退。底层 `offset+T<=max_slots` assert 越界；绕过 Handle、修改 device/dtype 或并发多模型并不受通用缓存契约保障。

**Confirmed：写入与读取。** QKV split/RoPE 后 K/Q permute；`offset=layer_past[0].shape[-2]`。K/V 分别写入 `[:, :, offset:offset+T].copy_(...)`；prefill T=P，同样写槽，但 `_attn` 仍读取原始 K/V。decode T=1，读取 `[:, :, :offset+T]` view。present 始终为有效前缀 view。新请求 past=None、offset=0，每次覆盖当前有效区；尾部旧字节不属于可见历史。返回的 past 与槽别名共享，不能拿它作独立历史快照或并发请求状态。

**Confirmed：dtype/device。** K 槽强制 float32；V 槽为 `qkv_proj.weight.dtype`。这是为了避开先发生的 autocast sanity 调用把 FP32 模型的 V 槽定成 half；不按本次激活 dtype 分配。因而在 autocast sanity 中 `copy_` 可能转换 dtype，不能概括为所有调用都只是位复制。比赛正常 FP32 对照中两者均 FP32。同一模型固定 device 是其使用前提；槽 key 本身没有 dtype/device 字段。slot 创建 device=key.device；分配/释放管理的 CUDA API 在 HIP 能否等价工作需另验，不能以接口同名视为本轮通过。

## 二、Shape/Stride 与隐藏成本

**Confirmed（源码算术）：** 设容量 C、有效长度 L、head dim D，底层 `[B,H,C,D]` 连续 storage 的 stride 为 `[H*C*D,C*D,D,1]`。有效 view shape `[B,H,L,D]` 保留该 stride；动态 cat 输出通常是 `[H*L*D,L*D,D,1]`。L<C 时二者完整 stride **不相同**（维度为1时连续性还有退化情形），每个 head 内 `[L,D]` 仍紧密。

因此 CHANGES 的“same shapes and strides”不能按字面当作全张量 stride 保证。**Contradicted：静态方案与动态方案完整 stride 恒等。** 哪些矩阵 leading dimension/批量 stride 被后端使用是另一问题；源码保留头内紧密布局不等于下游 kernel、数值舍入与耗时必然相同。

**Confirmed：不是零拷贝更新。** 每层两次显式 `copy_`、prefill 也拷贝；Python slice 每步创建目标/有效前缀 view，present 又创建 view。没有 index_copy/scatter；没有把 QKV 投影输出直接落到最终槽中。view 不复制数据，`copy_` 复制当前片段。KV 管理段没有 `.contiguous()`/`.clone()`，但其余 attention 并非无临时张量：rotary partial/pass 的 `cat`、`rotate_every_two` 的 stack/flatten、算术中间量、`_split_heads` reshape、`_merge_heads` contiguous 均保留。布局转换若物化数据仍可能产生复制，不能以函数体没有 clone 名称排除整个 forward 的 copy。

**Confirmed：同步边界。** 静态写槽没有显式 `.item()` 或每步显式 synchronize；分配预热、load、释放/resize、显存查询和最终结果回传位于其他边界。CUDA `copy_` 具体 kernel/API 调度与隐含等待在 gfx936 上 **Unknown**，不能把没有显式同步等同零主机成本。其 sampler 每步 EOS bool 同步也没有被 KV 消除。

## 三、比赛当前路径与历史路径

**当前集成 C1–C7：** `benchmark_inference` → `qkv_fp32_optimized.Solution` → `attention_rope_layout` → `rope_fp32_fused_mlp` → `rope_fp32_fused` → `rope_expanded` → `rope_sdpa` → `rope_cache` → baseline。`rope_sdpa.generate` 只包 Math backend 上下文，真正循环仍为 baseline `generate`。安装链保留 FP32/SDPA Math、grouped QKV、full-head fused RoPE、custom GELU；KV 未开启。forward 由原 ProGenAttention 经过 AST 定点改写 QKV split 和 rotary 组装；历史 KV 的两次 `cat(past,current)` 仍在。不能将旧 KV 分支视作当前集成默认实现。

**历史 H1：** `kv_rope.Solution` 继承 `submission/kv_static/solution.py`，构造专用 `kv_static_model.ProGenForCausalLM` 并安装 RoPE Cache。generate 设置容量 `P+G−1`（最后输出 token 不再送回模型），G=1禁缓存；reset令容量失效，保留 input-independent storage/views。每次 past=None 开始。各层 `_prepare_kv_buffers` 在 prefill 按 B/容量/dtype/device检查，以 `new_empty` 分配；仅保留一组几何，不像 Anthropic 同时保留多个B。decode复用 `(offset,length)` 对应的四个 as_strided view，分别两次 copy 更新及有效前缀读取。容量/几何改变时清 view 表。源码 `47214c6` 与 layout 运行提交 `b4d2a6c` 完全相同，本轮逐字节复核通过。

## 四、逐项对照

| 维度 | Anthropic Static KV | 比赛历史 KV / 当前集成 | 关键差异及等级 |
|---|---|---|---|
| Cache分配 | zeros，每(layer,B)，桶容量，可提前通过forward分配 | 历史new_empty，每层一组，P+G−1；当前dynamic cat | Confirmed：Anthropic可能额外清零/保留多个B |
| Cache更新 | 两次slice copy_，prefill也写 | 历史两次预缓存view copy_；当前两次cat | Confirmed：历史与Anthropic steady更新次数同阶 |
| Shape/Stride | `[B,H,L,D]`、跨head/batch容量stride | 历史相同机制；当前cat紧密L stride | Confirmed：不完全相同物理布局 |
| dtype | K FP32，V参数dtype | 历史及当前K/V均FP32 | Confirmed：不能移植默认FP16模式 |
| Prefill | 原K/V计算，另写槽 | 历史相同；当前无需额外写槽 | Confirmed：静态版增加prefill写入 |
| Decode | 有效前缀slice view | 历史预缓存as_strided view；当前cat输出 | Confirmed：Anthropic没有更少的view构造 |
| Attention输入 | stock手写QK/scale/mask/softmax/AV | 历史stock；当前Math SDPA/native | Confirmed：历史QK/AV探针不验证当前SDPA内部 |
| Copy/Contiguous | 更新保留copy_，其余forward仍可能物化 | 历史无新增decode contiguous；当前native不强制打包 | Confirmed：强制contiguous不是既有KV实际路径 |
| GPU kernel路径 | NVIDIA stock matmul/elementwise；无静态KV专用融合kernel | 旧DCU探针同名QK/AV；当前SDPA需另测 | Unknown：当前集成静态K/V下实际kernel/打包 |
| 内存 | 多B槽总和，`layers*B*C*hidden*(4+Vbytes)`，另有rotary/激活 | 历史一组FP32槽 `2*layers*B*C*hidden*4` | Confirmed：减少临时cat不保证峰值显存总下降 |
| 一致性 | 保持stock attention计算，placement/view重构 | 历史公开参考字符一致；当前新组合未测 | Inferred：位复制保数据；Unknown：新后端完整输出 |

## 五、历史 Profiler/Benchmark 交叉核对

H2：`exp/kv-rope@47214c661aa708e4f645cb4bf76458ac54b15def`，Torch2.4.1/HIP6.1.25065/device BW。保存的四负载两轮 Benchmark，baseline→KV耗时变化依次 −1.17%、−0.20%、+0.26%、−0.39%；KV+RoPE相对RoPE依次 −0.05%、+0.46%、+0.70%、+0.26%。记录中的完整生成比较均一致，后三负载轮次方向可反转。**Confirmed：没有稳定显著收益；不是每个负载都无收益/都回退。** 这些结果不包含当前grouped QKV/fused RoPE/GELU集成。

同一 B1 8步窗口（1prefill+7decode）已存聚合CSV，本轮重新核对全部已存算子调用次数：cat 1243→865（−378=27*2*7）、copy_ 2837→3269（+432=27*2*8）、contiguous均27、clone均1539；host kernel launch 10218→10272（+54），原始设备活动10821→10875（含copy）。**Confirmed：历史优化不只是消除分配，还显著减少逻辑历史读写；但steady每层两个更新算子/提交没有减少，prefill多54次写入。** 全模型cat仍多不证明KV仍cat；clone计数不证明copy归属KV。

H3：`exp/kv-rope@b4d2a6c3bab76a367529613edf93c5e291b8b81e` 的 `pair.IFfYRr`，第一层捕获后的独立QK/AV热数据探针。B8、L159：动态stride `[244224,15264,96,1]`，静态 `[440832,27552,96,1]`，C287；shape均 `[8,16,159,96]`、offset0、FP32。QK+AV累计kernel中位21.76→22.08µs，各2kernel/2launch，同名kernel，原路径未见隐式clone/contiguous/copy。人为pack后含copy总79.52µs、4kernel。本轮24组shape/stride/dtype与原始result.json核对一致；耗时引用已有离线报告，未重算全部时间统计。

**Contradicted（限这些探针）：** “静态缓存因重复contiguous而显著拖慢QK/AV”不是该实现的观测事实。**Unknown：** 完整模型带宽竞争、TLB/cache、allocator成本及更新→Attention关键路径。H2没有完整KV更新trace（trace=false），H3只有独立乘法探针；不能拼接不同进程作为完整decode关键路径。

N1：当前集成 `11e27f8` 的 B1/B8 8步Trace与完整ABBA独立保存，支持当前动态cat仍值得调查；Attention Direct cat378次，partial归属3.562/5.640ms。不能把这些毫秒全算作静态KV可回收收益，也不能把H2增量直接套到N1。当前SDPA对容量stride K/V是否触发reshape物化/布局复制 **Unknown**；native只表示没有显式contiguous，不能保证后端内部无copy。

## 六、收益来源、一致性风险与最小实验

**Inferred：** Static KV 主要减少O(L)历史拼接读写及临时storage申请，而非消除两个追加提交。以FP32、H16/D96为例，逻辑写字节从每层 `2*B*H*L*D*4` 降至 `2*B*H*D*4`（decode单token）；真实DRAM流量、缓存命中与收益并未实测。固定launch/host开销可掩盖节字节收益，但不能仅凭该合理解释认定已证实根因。

纯PyTorch槽、copy和view可移植到HIP；收益仍受HIP allocator、SDPA math、rocBLAS stride选择影响。A100/H100环境、Torch2.8 CUDA栈、NVIDIA kernel/driver预热与该套件score路由的CUDA原生库不能视为gfx936有效路径；score融合库不是static KV的必要实现，不能把其收益归给本方向。

新实验必须保护：FP32 K/V，RoPE offset取有效长度而非容量，prefill输入布局，过去token顺序，G=1/P+G−1边界，跨B/长短请求重用，旧尾部不可见，present别名与并发限制；SDPA因stride变换可能改变计算路径/舍入，即使K/V字节一致也需完整Token验收。

未来最小方案：先在当前集成固定提交上做**动态KV vs 既有缓存view机制**单变量对照，不先复制Anthropic多B池/桶/清零。先B1/B8的8步CPU+DCU窗口定位更新、写view及Math SDPA实际shape/stride/dtype/offset、copy/clone/contiguous和kernel计数；同时保留无Profiler同窗口。若有可信局部收益，再四负载完整生成反序ABBA、逐Token比较和重复请求交叉测试。不要为采样方便启用强制contiguous，也不要把有限局部allclose当验收。

进入实现前仍缺：当前版本静态stride与Math SDPA兼容性/打包证据、更新关键路径、无采集可重复收益门槛。没有这些，不推荐重做通用KV管理框架或默认集成。
