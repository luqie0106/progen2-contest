# P0-B：Sampler Exact 源码审查

## 判断

**No-Go：直接移植 Anthropic 随机采样循环。Need More Evidence：比赛专用 position 缓存/贪心选择微实验。** 比赛生成流程已经避开该方案多数目标开销；可确认有小型候选操作，但没有确认可观端到端收益。

证据编号见 [evidence_index.md](evidence_index.md)。Exact 是特定调用域、浮点链、RNG与停止语义下的契约，不能由名字推广到Torch2.4.1/HIP或当前比赛。

## 一、Anthropic 的实际生成流程

入口 A1–A4：`progen2_opt.api.sample`（导入generate.sample）→ `generate.sample` → `Handle.unit` → sanity/ensure_slots → stock `set_seed` → `_install_sampler` 临时shadow `model.generate` → stock `sample.sample` → `generate_exact` → stock/已patch模型forward。生成后shadow把token拷回host计算SHA，stock sample还按行回CPU解码，最后truncate控制字符并组装输出。不是直接替换比赛Solution接口。

`sampler_exact.install()` 是另一个通用shadow辅助入口，仅接收有限的 `do_sample=True` 参数形态，否则调回原generate；实际Handle路径用的是 `progen2_decode._install_sampler`，不能混为一个安装入口。其shadow在finally恢复，记录一次调用及token SHA只证明执行身份，**不等于同时与stock逐Token对照通过**。

**Confirmed（A3，generate_exact 35–77）：**

1. 按输入device取config EOS，检查输入不含pad。`bool((input_ids==pad).any())` 在GPU输入时发生请求级host scalar同步。按stock interleaved index_select展开num_return_sequences，保留行顺序。
2. 创建output `[B,max_length]`（pad初始化）、全ones mask、`arange(max_length)`位置表、unfinished bool及pad向量。out复制前缀；max_length是总长度，不是比赛max_new_tokens。
3. 首步past=None，模型输入完整前缀；以后输入out最后一token。position为对应静态slice，mask为全ones有效前缀slice。传 `use_cache=True, return_dict=True`。mask tensor是view，模型内部仍执行mask格式/浮点转换，不能声称整个mask路径零kernel。
4. 取最后位置logits，保持warper对象及顺序；temperature/live top-k/top-p → softmax → `torch.multinomial(...,1)`。没有改成argmax，也没有融合softmax/multinomial。仅有效k等于vocab时去掉不排除任何有限logit的top-k。
5. 对所有B行仍先采样，包括已经结束的行，再where(unfinished,next,pad)，写out[:,cur]、cur+=1、unfinished &= next!=eos。已完成行持续输入pad，不移除、不压缩batch，mask继续ones。
6. 长度达到max_length，或 `not bool(unfinished.any())` 时停止。GPU EOS reduction+host bool在未达最大长度的步骤仍同步；最终步因Python or短路不做any。不是无同步生成。

**Confirmed：Exact保持与替换的边界。** 保留forward所安装的计算链、warper浮点算子及次序、softmax、multinomial默认设备随机流和每步全batch抽样；替换/缓存整数position、全ones mask扩展、pad选择、输出累积及unfinished/stop bookkeeping。所谓融合主要是缓存与用较少PyTorch整数/布尔算子重写，不是一个覆盖整个sampler的自定义GPU kernel。

## 二、Exact 成立的前提与限制

| 项目 | 保证前提、边界 | 等级 |
|---|---|---|
| RNG | seed在sanity/槽分配之后设置；同一torch设备generator状态、相同概率、相同shape/dtype及抽样调用顺序；不能只比seed | Confirmed：调用顺序；Unknown：跨版本/设备随机数逐Token一致 |
| 已完成行 | 仍消耗整batch抽样，where只覆盖结果；提前跳过finished行会改变RNG消耗 | Confirmed |
| logits | sampler保持forward调用，但exact模式另patch rotary/KV；sampler不独立证明这些patch或不同kernel舍入相同 | Confirmed：源码保留链；Unknown：跨硬件整体逐位一致 |
| top-k identity | k覆盖vocab、有限值及原warper仅threshold过滤；非有限logits、修改warper/processor不在本次证明范围 | Inferred |
| position | 无pad、等长上下文，全ones cumsum−1等于arange；prefill 0..T0−1、decode cur−1；pad上下文被assert拒绝 | Confirmed |
| mask | 外部mask全ones；EOS后的pad仍在有效长度内，不能改成pad=0 mask或压缩行 | Confirmed |
| EOS/extent | 正常stock单个EOS、pad token、max_length>T0、无额外stopping/logits processors等该调用域；EOS发生当步输出后更新unfinished | Inferred：此域内整数恒等；Unknown：所有HF选项兼容 |
| 边界 | while True无进入前长度检查，若T0>=max_length会写out[:,cur]越界；没有通用多EOS列表处理 | Confirmed：不能作为任意generate替代品 |
| 同步移除 | 只可删与结果无关的等待；依赖GPU EOS的host停止仍须读状态或设计等价机制 | Confirmed：这里没有消除该同步 |

外部CHANGES宣称bitwise，仓库所见测试主要验证路由/槽分配；`test_decode_memory.py:133–157`有tiny CPU prefill+一步decode的torch.equal断言，**不是比赛完整生成或真实HIP验证**。本轮未运行这些测试。搜索到的测试未提供可追溯的gfx936随机采样exact报告；该项 **Unknown**。

整数运算恒等只覆盖整数状态；若模型输出或概率浮点路径发生差异，随机采样会放大分歧，不能用allclose保证token。相同代码在不同Torch/CUDA/HIP版本使用相同seed，也不是RNG消耗与multinomial实现一致的充分条件。

## 三、比赛实际计时与调用链

C1–C7：`tools/benchmark_inference.py` 加载选定Solution；每次reset在计时外，测前synchronize；计时覆盖 `solution.generate(prefixes,G)` 和结束synchronize；之后校验输出及公开参考逐字符一致率。初始化/模型加载不计时，输入tokenize/tensor创建、最终cat、CPU结果回传及字符串转换在generate内计时。`public_test.py` 同样调用该接口及前后同步。不可把外部项目加载或score路由收益计入本比赛生成。

当前 `qkv_fp32_optimized` 的继承链见Static KV报告；`rope_sdpa.generate` 设置请求级Math上下文后调用 baseline.generate。基线循环直接 `self.model(input_ids=next_input,past_key_values=...,use_cache=True,...)`；**没有调用model.generate，也没有调用prepare_inputs_for_generation。** 后者含cumsum/masked_fill的代码存在不等于正在执行。

生成恰好G步。最后位置logits → allowed_ids顺序的20列index_select → argmax → allowed_ids index_select并unsqueeze → GPU token tensor作为下步输入。每步只Python list.append token对象，不逐步cat全部输出或回CPU；结束才一次cat→detach→cpu→tolist→token字符串。没有softmax/temperature/top-k/top-p/multinomial、EOS停止、unfinished或padding向量。

模型forward仍在position_ids=None时每次 `arange(past_length,past_length+input_len)` 及unsqueeze/view（C3:407–418）。全文件检查显示position_ids在模型主体后续不参与embedding/attention计算；RoPE位置由past长度offset独立确定。**Confirmed：这是可避免的整数tensor构造候选；Inferred：从Solution传等价静态view即可跳过arange而不动核心FP32浮点运算。** 不能为省一个arange把RoPE offset或past长度误改为容量。

## 四、两者逐项对照

| 维度 | Anthropic | 当前比赛 | 结论 |
|---|---|---|---|
| 循环/输出长度 | HF采样语义shadow，EOS或总长停止 | 自定义G步，返回新后缀 | Confirmed：不能换成外部循环 |
| Position | static arange切片替代HF cumsum链 | 无HF cumsum；模型每步一个arange构造 | Confirmed：只能针对剩余小操作 |
| Attention Mask | 全ones mask切片，内部仍转换 | 不传外部mask；SDPA prefill causal，decode单token无mask分配 | Contradicted：比赛每token重新构建padding mask |
| Padding | assert上下文无pad；finished行输出pad | 等长token前缀，不做生成padding | Confirmed：无该bookkeeping可融合 |
| EOS | 每步比较/unfinished.any，host bool同步 | 固定G，不读EOS | Contradicted：可移植EOS同步消除收益 |
| Token选择 | warpers/softmax/multinomial | 20候选贪心三算子链 | Confirmed：不允许随机化 |
| CPU/GPU同步 | 请求级pad断言、逐步stop、输出host回传等 | 入口H2D、出口D2H/结果读取及外围同步；循环无host scalar分支 | Confirmed：没有源码层逐Token scalar同步；Unknown：底层所有等待 |
| 输出累积 | 静态out每步copy替代逐步cat | list保存GPU token，结束一次cat | Confirmed：改静态out可能反增每步写入 |
| 固定形状 | bucket槽/ones/pos；有效历史仍增长 | 固定B、decode Q=1、K长度增长 | Inferred：小整数表/选择融合可试；不是自动固定整个模型shape |
| 框架优化 | eager若干算子变少 | inference_mode已启用、compile关闭 | Confirmed：无需再建议加inference_mode；没有现成融合选择链的证据 |

**比赛规则确认（C7）：** 可以在独立作品目录增加内部实现，保持generate接口/任务/返回含义；必须20候选最高logit、并列按 `ACDEFGHIKLMNPQRSTVWY` 第一项，固定长度，禁止随机、temperature/top-k/top-p和EOS提前结束。下一轮可重构内部整数状态，本轮不实现，也不修改baseline/测试器。

## 五、已有 Trace 复核

**N1：使用当前可追溯集成证据，而非旧RoPE+SDPA冒充当前状态。** 原包 `reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz`，运行 `integration/fp32-optimized@11e27f8`，FP32/Math SDPA/native/grouped QKV/full-head fused RoPE/custom GELU，KV/compile关闭；Torch2.4.1/HIP6.1.25065/device BW。B1/B8各8步，1prefill+7decode。公开完整四负载ABBA在独立进程，不能把短窗口耗时当成绩。设备名BW是产物事实，gfx936目标由任务给定；本轮未额外读取设备核验ISA。

本轮脚本直接从tar读取两Trace，并复用既有launch明细；不改correlation/模块归属算法。结果见 [offline_audit.json](offline_audit.json)。

| 捕获量，各完整8步窗口 | B1 | B8 | 解释 |
|---|---:|---:|---|
| CPU arange ranges | 16 | 16 | 包含嵌套overload范围，不能当16次独立launch |
| 既有arange关联launch rows | 8 | 8 | 支持每次forward位置构造；源码辅助语义识别 |
| argmax ranges / launch rows | 8 / 8 | 8 / 8 | 贪心选择存在 |
| index_select ranges / launch rows | 24 / 24 | 24 / 24 | 全模型含8次embedding、16次候选/选中ID索引，不全归sampler |
| item / _local_scalar_dense | 0 / 0 | 0 / 0 | 仅表示捕获中未观察到；与无逐步host scalar源码一致 |
| cumsum / multinomial | 0 / 0 | 0 / 0 | 不支持HF采样开销假设 |
| cat ranges / launch rows | 379 / 379 | 379 / 379 | 含模型KV与最终输出，不能全归生成控制 |
| D2H活动 | 1 | 1 | 与一次最终结果回传相容；未观察到逐Token D2H |
| D2D活动 | 385 | 0 | N1旧归属报告不可直接替代本轮分析；不能把D2D叫采样或KV拷贝 |
| hipDeviceSynchronize API | 3 | 3 | 含采集边界，不是每token一次 |

现有launch明细的arange kernel累计Duration B1/B8为17.76/17.44µs；argmax为111.20/128.16µs；index_select全模型128.16/176.96µs。**这些是累计设备活动时长，不能相加宣称端到端收益或上界。** 特别是index_select含embedding，不能全部分配给token选择。本轮不提供无依据的百分比加速预测。

N1已有时间线：带Profiler生成+同步约386/381ms，无采集同窗口约190/189ms，扰动约2倍。捕获活动补集和主机提交API说明可继续调查主机供给，不证明这些空档由sampler造成，也不等于可回收预算。模型小kernel、Math SDPA prefill mask操作与控制状态必须区分；不能把tril/fill等都算HF padding mask。

H4旧 `pair.mpW1Vc@31b0a4534234dac758f9844eb57a4d5c47a64d6a` 的B1显式decode链有host提交滞后证据，适用旧baseline/RoPE+SDPA、早期decode与带采集情境。它不是当前集成生成控制的关键路径证据。**Unknown：** 当前正常推理中位置/选择链占比，是否足以支持复杂融合，CPU Python开销与具体可回收idle，去除等待后的全负载收益。

## 六、候选、风险与最小实验

| 候选 | 收益机制/不改变核心FP32的条件 | 决策 |
|---|---|---|
| 等价position静态表+view | 避免每forward arange；传相同整数shape/device值，保留RoPE offset及其余forward | 第一优先小验证，Need More Evidence |
| 20候选gather+argmax+ID映射融合 | 直接读取原logits，不改变logits计算；保持20候选顺序及first-index tie，输出long同device | 次优先，Need More Evidence；需先独立验证非有限值/并列规则 |
| 静态out每步写入 | 替代的仅是结束一次cat，还可能增加G次写入 | 暂不投入，No-Go作为先验加速方案 |
| 全ones mask/EOS融合 | 比赛未执行这些状态操作 | No-Go |
| 引入sampling/softmax或修改logits | 与比赛贪心规则冲突/可能改数值 | No-Go |

未来最小方案先做position view单变量：固定当前集成SHA与同一模型tokenizer，A原路径、B从作品Solution传等价position_ids切片；不改浮点、mask、RoPE或KV。先源码与短窗口验证arange从8个launch减少，且无新增copy/同步；检查P32/P512、G1/64/256/512、跨B与长短请求位置、首token及最后decode边界。若局部开销下降超过噪声，再完整四负载无Profiler反序ABBA，逐Token及第一次分歧定位；公共参考一致与A/B输出相同均需保存，不能只比较logits allclose。

位置表可在构造时预建为输入无关的int64/device长表；prefill传`[1,P]`、decode传`[1,1]`，保持原模型构造的shape，而非照搬Anthropic扩展为B行。不要把整表每次请求重建所需时间藏到计时外，也不应引入新的输出/KV请求状态缓存；初始化资源与设备迁移策略应在实验记录中写清。

贪心融合若后续单独做：用原logits的20列作oracle，必须验证相等值取最前allowed_id，NaN/±Inf与torch.argmax行为，索引dtype/stride/B边界，不能改成全词表argmax或按token ID排序。融合的整数/比较与访存重排不会自动证明完整生成一致。先验证选择kernel契约，再完整生成；不要和position缓存一起首轮改动。

无随机采样即无比赛RNG消耗需要保留；若另研究Anthropic sampler本身则须记录完整generator状态与调用形状，seed相同不够。EOS不应新加；mask维持None；位置表内容和输入不允许跨请求污染。CPU/GPU异步只可在同流依赖正确时使用，不能删除返回结果所需同步或更改计时边界。
