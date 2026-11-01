# 原始Position路径与最小缓存方案

基线：`8a0d526b5f7ce49a30736d05c841aee093e30c01`。候选：`position_state_cache/solution.py`，直接继承`qkv_fp32_optimized.Solution`。本轮没有修改原文件、模型权重文件、Benchmark或输入。

## 原路径与十项核对

实际调用：`tools/benchmark_inference.py:84–134` → 选定Solution → 继承的`rope_sdpa.Solution.generate`（请求级Math上下文）→ `baseline.Solution.generate:90–152` → `ProGenForCausalLM.forward` → `ProGenModel.forward`。

类继承保持：`qkv_fp32_optimized` → `attention_rope_layout` → `rope_fp32_fused_mlp` → `rope_fp32_fused` → `rope_expanded` → `rope_sdpa` → `rope_cache` → baseline。grouped QKV、full-head/fused RoPE、custom GELU、SDPA Math均由原安装器提供，候选不重新实现它们。

| 问题 | 本轮结论与证据等级 |
|---|---|
| 1. CPU还是GPU arange？ | **Confirmed（源码）**：`ProGenModel.forward:416–418`在input_ids.device上创建。正常服务器为HIP `cuda:0`；本地数值测试为CPU，不能混称GPU实测 |
| 2. 每Token几次？ | **Confirmed**：每个生成步骤一次顶层forward、一次逻辑arange；不是每层一次。G步包含一次prefill、G−1次decode；历史8步Trace有16个嵌套CPU arange范围、8条对应launch，不能双算 |
| 3. shape/dtype/device？ | **Confirmed**：原arange一维[L]，unsqueeze/view后[1,L]，long/int64，设备跟随输入。prefill L=P，decode L=1；stride=[L,1]，连续，原storage_offset=0 |
| 4. 是否发kernel？ | **Confirmed（历史N1）**：可追溯当前集成运行`11e27f8`的B1/B8 G8各8条arange关联launch；**Unknown**：本候选实际消除多少次，需新采集 |
| 5. 是否同步？ | **Confirmed（源码）**：原构造及新get均无item/cpu/synchronize；只读shape/device/numel是元数据。**Unknown**：特定后端/分配器隐含等待的实际时长。历史无逐Token scalar读取证据 |
| 6. 是否每步重建？ | **Confirmed**：每次position_ids=None都重建；数值区间随past_length递增，结构相同，不是每步数值相同 |
| 7. 是否索引RoPE？ | **Confirmed（所审查模型）**：position_ids在构造/reshape后不用于主体计算；RoPE在Attention用layer_past有效长度得到offset，独立于position_ids。新方案仍保留位置值，不删除该语义 |
| 8. Prefill/Decode？ | **Confirmed**：prefill offset0，值0..P−1；decode第j步（j=1起）offset=P+j−1，值为单一offset。G步最后输入位置=P+G−2 |
| 9. Batch/长上下文？ | **Confirmed（源码及CPU位置测试）**：位置行不扩展为B行，B1/B8都是[1,L]；P512同样取view。实际四负载端到端行为仍**Unknown** |
| 10. 是瓶颈吗？ | **Contradicted**：“源码有arange即可证明是瓶颈”。历史设备累计仅约17µs/G8；主机代价、可回收idle及本轮端到端收益均**Unknown** |

`prepare_inputs_for_generation:578–604`中的cumsum/mask路径没有被比赛循环调用。循环直接forward、20候选index_select→argmax→ID映射、固定G步；原有结束一次cat/cpu/tolist不变。候选没有引入EOS、padding、mask或随机采样。

## 实际实现

`position_state_cache/core.py:12–36`：单模型实例拥有一张只读的int64一维arange表。生产构造器按Attention causal buffer的完整context limit预分配；稳态get仅做整数边界检查、元数据读取、slice及view。先切一维再`view(1,L)`，保留原[1,L]的确切stride；slice后的storage_offset=offset，**有意不同于新分配的原arange offset0**，但逻辑值/shape/dtype/device/stride完全相同。

`core.py:39–67`：读取**实际加载的模型实例**transformer.forward源码，仅匹配position_ids=None分支内原两行构造，替换成`lookup(past_length,input_shape[-1],device)`。保留签名、原显式position_ids分支及其余AST。安装不匹配就报错，不重试、不回退；只绑定该实例，不改全局ProGenModel.forward或磁盘模型文件。

选择实例内定点AST替换，避免复制整段生成循环或添加每步hook。项目原grouped QKV/full-head安装器也采用源码定点变换；本轮的实际变换范围单独测试，不能仅凭类似做法认定正确。

**Confirmed（本地AST检查）**：除两行位置构造之外，forward所有AST节点相同；原模型类和A实例未被patch。**Inferred**：原FP32计算次序保持；缓存整数view对后端调度的性能影响未知。数值验收仍须完整生成，不能由AST相同代替。

服务器worker记录实际类文件路径/哈希，要求它与仓库受审模型文件一致；避免从tokenizer旁`models`导入到另一份实现。A/B同进程安装身份检查复用原`qkv_combination_worker.identity`，验证27层grouped QKV、full-head表、原SDPA/native与GELU、参数FP32及compile/KV关闭，不修改其算法。

## 生命周期与支持范围

| 场景 | 实现及限制 |
|---|---|
| 所有权 | 模型实例独有cache及独有函数globals；没有全局单例、请求cursor或输入/生成结果 |
| 初始化 | 按context limit预建，与输入内容无关，计时外只做允许的输入无关准备。新增存储为limit*8字节；如limit2048即16KiB，真实limit看runtime.json |
| 长度 | 实际作品完整预分配，不在正常请求中扩容。helper支持小初始容量、按max(end,2C)增长并截到limit；超context显式失败 |
| 扩容成本 | 重新arange，不copy旧表，值仍从0开始；不是零成本扩容。旧view仍有效；替换只保留一张当前表 |
| dtype | 固定torch.long，不随模型浮点dtype变更；当前实验模型必须FP32 |
| Batch变化 | get不依赖B，不持有请求历史，B1/B8/B4无需重建位置表 |
| 多轮请求/reset | 原reset保持不变，无需清只读公共整数；每步offset仍由本请求past.shape算，旧输出/KV不进入cache |
| Device变化 | helper检测实际输入device变化并在新device重新arange，替换旧表，无显式跨设备copy/sync；构造限单设备，迁移时分配开销不可隐藏 |
| 完整Solution迁移 | **不新增原地跨设备迁移支持**：父类RoPE表、allowed_ids等已有资源没有统一.to迁移协议。实际支持是在目标设备构造新的Solution；helper迁移不等于整个集成模型迁移通过 |
| 内存 | 无按token累积的view列表；新表替换旧表、临时位置view退出forward即释放引用。外部保留/修改内部view不属API契约；未做DCU长时泄漏实测 |
| 并发 | 稳定device/完整预分配时只读命中没有位置cursor冲突。并发扩容或迁移不受支持；完整Solution并发生成也未经本轮验收。没有为此加锁或重构共享推理架构 |

**Confirmed**：没有新增核心FP32运算、QKV/RoPE/SDPA/MLP/KV更新、token选择或显式同步。**Unknown**：新的Python get调用与slice/view成本能否小于原arange路径成本；该问题必须测量。
