# Attention out_proj FP32 独立实验：NO-GO

**最终决定：NO-GO，停止当前候选及受保护 Python 路由的模型接入。没有启用任何优化。**

分支 `feat/attention-out-proj-fp32`；最新基点在实验建立时已 fetch 核验为 `integration/fp32-optimized@6587f9b7f9d90c3483c4c3f4627e0d6da8a55e56`。最终交付 commit 由 `git rev-parse HEAD` 或提交/推送结果取得，报告本身不嵌入自引用 hash。没有修改 main、没有 merge 到 integration。

## 回答实验问题

1. **merge 是否实际成本点？** 首 decode 的12个真实样本共享 storage，无 clone/copy_、GPU kernel或正向 allocator 事件：layout整理为 **NO ISSUE**，仍有CPU元数据开销。12个prefill样本确有 contiguous/clone/copy_ 和独立copy kernel，真实模型Trace约4–44μs。没有为消除prefill复制而修改SDPA或数学顺序。
2. **Default GEMM 是否足够好？** 当前M=8采样中，8项native index与Default均呈现同一个完整kernel符号/launch配置；没有观察到更快kernel。M=1/4的8项候选全部在严格逐位门失败。没有证明Default全局最优。
3. **是否有稳定更快的FP32 solution？** 本轮未找到；API返回152项，只对固定8项做受限数值筛选，未穷举。M=8样本全部通过数值门，但kernel无新收益证据。
4. **wrapper是否吃掉收益？** 是，针对当前受保护Python路由。F.linear direct阶段观察约1.7–4.1μs调用wall下降；nn.Module+必要分支阶段9325平均反而慢2.789μs，native Default慢5.197μs，三个层的平均都为负，诊断区间也均在负gain侧。不能把direct微基准收益当成可兑现优化。
5. **真实模型短窗口有净收益吗？** **未测试，不能宣称有或没有。** P2代理已失败，按用户允许的分层停止规则，不做P3接入或P4完整Benchmark。没有为补齐表格强行写复杂实现。

## 源码、shape与数学边界

最新基点入口为 `qk_joint_rope`，继承 `qkv_fp32_optimized` 等集成路径；安装链没有改变本实验的边界：`SDPA → ProGenAttention._merge_heads → out_proj → resid_dropout`。

`progen2/models/progen/modeling_progen.py` 中 `out_proj=nn.Linear(embed_dim,embed_dim,bias=False)`。三层真实模块路径 `transformer.h.{0,13,26}.attn.out_proj`；weight `[1536,1536]`、stride `[1536,1]`、连续FP32 cuda:0，bias=None。输入/输出 `[B,T,1536]`。

|负载|prefill M|decode M|prefill merge输出stride|decode merge输出stride|
|---|---:|---:|---|---|
|B1/L32/G256|32|1|[49152,1536,1]|[1536,1536,1]|
|B8/L32/G256|256|8|[49152,1536,1]|[1536,1536,1]|
|B4/L32/G512|128|4|[49152,1536,1]|[1536,1536,1]|
|B4/L512/G64|2048|4|[786432,1536,1]|[1536,1536,1]|

完整SDPA输入到merge的shape/stride/storage清单在首轮报告和原JSON；三层均实测。四维merge执行permute(0,2,1,3).contiguous()再view；decode退化维使其无需复制，prefill复制。out_proj本身未见隐式clone/copy_。只覆盖prefill和首decode，不外推所有cache长度。

Block仍为 `attn_output + feed_forward_hidden_states + residual`。没有提前residual，没有residual/LayerNorm/double-add/MLP融合，没有修改fc_in/fc_out、QKV/RoPE/SDPA/KV cache，没有HIP Graph或低精度，没有改变FP32数学顺序、baseline、public_test或Benchmark口径。既有MLP fc_out的shape/solution结论没有用于本实验。

## 阶段与证据索引

|阶段|运行提交|结果/原始证据|
|---|---|---|
|真实边界/layout/Default计时|a3defa5|[首轮审核](evidence/IUOXOjWi/REPORT.md)、[原始Trace/JSON/rocBLAS/drift子包](evidence/IUOXOjWi/raw-evidence-without-real-tensors.tar.gz)|
|native库/头文件能力|66ece7c及后续补包|[API审核](evidence/IUOXOjWi/NATIVE_API_REVIEW.md)，原包随目录保存|
|24组shape/solution inventory|195e71f|[枚举审核](evidence/IUOXOjWi/SOLUTION_INVENTORY_REVIEW.md)、shape-inventory原包|
|8项严格decode数值门|6176b9b|[数值审核](evidence/IUOXOjWi/NUMERICAL_REVIEW.md)、完整输出原包、numerical_audit.json|
|M8 direct微基准|bbdd2fd|[648条计时审核](evidence/IUOXOjWi/M8_MICRO_REVIEW.md)、m8-micro原包、m8_micro_audit.json|
|M8 nn.Module路由代理|eb36ac4|[216条计时审核与停止决定](evidence/IUOXOjWi/M8_ROUTING_REVIEW.md)、m8-routing原包、m8_routing_audit.json|
|候选短窗口真实模型A/B|未运行|P2失败后停止，不伪造数据|
|完整Benchmark|未运行|前置门失败后停止|

所有下载包SHA256记入各阶段报告。首次完整包593,825,399字节，保留于本机 `C:/Users/wl/Desktop/运行结果/capture.IUOXOjWi.tar.gz`，SHA256 `6b2feb11f8e254cb2590f231cb2a643dca9e10be99f3affd987d40e8ad766c65`。Git中子包仅排除48份大型real_tensor文件，其余首次原始证据保留；后续原包均完整归档。

## 数值结果与性能限制

首轮Default重复中M=1/4本身有末位漂移，27份差异输出已独立复算；没有因此设新容差。候选M=1/4首次比较全部失败，不进入其性能测量。M=8在三层、各三次的8候选输出全部有限/逐位一致；包含Default controls在内168次完整输出比较经CPU独立复算全部符合报告。后续fresh门只有记录标记，没有成功输出副本，不冒称再次独立重算。

失败样本完整记录differing elements/max abs/max rel，最大候选abs误差3.814697265625e-6；不是接受阈值。差异输出未回注模型，logits/token影响未知。首轮Default前两个生成token与公开参考34/34一致，只是Default诊断，不是候选A/B或完整验收。

rocBLAS真实参数为column-major T,N,1536,M,1536，alpha1/beta0、全FP32、leading dimensions1536、atomics_allowed。native0是Default控制，不是新搜索候选。查询API的0.6–0.8ms级host成本与固定index dispatch成本分开记录；从未放在模型逐token路径中。

所有成对raw样本保留。bootstrap区间只是单会话、12个repeat-index block、三层固定tensor、10000次/固定seed的未修正诊断区间，不冒充跨机器CI。Event跨度含host供给气泡；kernel净时长来自相关Trace，不能与host/wall直接相加。ROCtracer重复flow警告保留，使用明确runtime correlation和CPU包含关系核对，不依赖有警告的flow start或GPU时间邻近。

## 结论边界

NO-GO针对**当前有限候选与路由实现**，足以停止本分支的接入/扩大验收。它不证明未测144个索引都无效，也不证明所有C++调用实现或其他机器/输入均无优化空间。没有稳定可兑现收益，不自动扩大搜索，不继续复杂实现。本分支只保留可复核的实验工具与证据。
