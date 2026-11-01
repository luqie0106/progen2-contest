# FP32 FlashAttention 下一步技术决策

日期：2026-11-01。唯一推荐：**DIAGNOSE**，仅限一次有资源上限的分段数值诊断。本轮只形成方案，未执行该诊断。

## 阶段与证据身份

阶段 A 已先成功提交：`2c832bd0bbde1ece3ed486fb48a00a2754330eb0`，文件为[numerical_failure.md](numerical_failure.md)。本文件及其离线证据属于后续阶段 B/C，不修改测试原型`ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a`或冻结协议。

沿用阶段 A 的原始目录R：`data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk/`，归档SHA256为`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`。保存张量`failure_tensors.pt`自身SHA256为`9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985`。

除阶段A已索引材料外，本轮只读取以下既有证据：

- `experiments/fp32_flash_attention/fp32_forward.py`，以及R中同字节源码和编译缓存。
- R/triton下两组`_prefill.ttir/ttgir/llir/amdgcn/json`。缓存不在16文件归档中，单独保留在原始目录；本轮[offline_decision_evidence.json](offline_decision_evidence.json)记录其内容SHA256及静态观察，未提交缓存本体。
- 已有`experiments/fp32_flash_attention/review_numerical_failure.py`的受限读取器及FP64诊断函数。新离线JSON保存Head10/Query14全部32个Key的诊断分数、概率及有限的CPU归约顺序示意；它们不是设备内部观测。
- [当前集成性能报告](../fp32_integration_current_state.md)、`reports/fp32-current-evidence/summary.json`以及其中指向的既有B1/B8短窗口资料。
- `baseline/solution.py`、`attention_core/core.py`、`qkv_fp32_optimized/solution.py`和`public_test_data/public_cases.json`。

本文的Confirmed指现有记录、源码/编译文件和可复算离线量；Inferred指技术判断；Unknown指尚无直接设备证据的问题。所有新的时间/次数上限均为未来诊断的管理预算，不是测量值或性能收益。

## 问题1：最可能的数值阶段

**Inferred：先检查QK归约和score形成，再检查Softmax与PV/归一化顺序。** 这不是已定根因。仅有最终输出不能唯一分解各阶段误差，FP64模型也不能替代设备内部值。

### 1. QK点积及FP32归约顺序：首要验证对象

- Confirmed：原型先做IEEE FP32 dot，再乘scale。现存非因果L32缓存TTIR的QK为`16x128xf32 * 128x32xf32`；AMDGcn文本含`v_mmac_16x16x8_f32`。保存的Gaussian/near-uniform误差较小，放大Q/K的fixture误差较大；输出可重复不等于与Math SDPA相同归约。
- Inferred：不同dot归约/硬件累加顺序可引起score gap偏差，再经敏感Softmax放大。Head10/Query14的FP64双主导Key模型中，V[1,16]=-2.9254255294799805，V[21,16]=2.1558008193969727；对两score差的局部输出导数约-1.2660099011570964。解释保存的正向输出差7.742643356323242e-5，线性化所需gap变化约-6.115784204567982e-5。这只是等效敏感度，不是测得的QK误差。
- 量级：对同一保存输入，先将乘积舍入FP32、再顺序/逆序/二叉加和的CPU示意，相对FP64的score-gap偏移分别约-3.8932e-5、+2.2104e-5、-8.4140e-6。顺序与逆序模型的gap相差约6.1035e-5，与上述等效gap变化同量级；但这些示意不是MMAC/FMA模拟，不能认定哪一个等于GPU或厂商BLAS。
- Unknown：没有原型/厂商真实QK值及累加次序，尚未直接验证根因。
- 最小证据：保留原BM16/BN32/D128计算形状，捕获包含Query14的tile之32个raw QK和scaled score；和显式标为“独立重建”的FP32控制链比较。

### 2. scale位置及舍入：与QK耦合的次要对象

- Confirmed：原型用dot后乘scale；scale的Python值与冻结协议相同。缓存TTIR有f32 scale常量及dot后mulf，不是FP64乘法。此前记录的上游PyTorch路径先缩放Q/K，尚未证明厂商native相同。
- Inferred：运算位置及operand舍入会改变score；两条已有FP64模型在超界输出处只差约1.83e-6，因此该模型中的operand缩放差不能单独复现7.74e-5差值。真实FP32dot因输入缩放而改变的累加误差并未被该FP64模型覆盖，不能据此排除scale。
- 量级与直接验证：缺少真实score，当前不足以单独归因。
- 最小证据：相同设备上，对同一Q/K比较`FP32_matmul(Q,Kᵀ)*scale`和`FP32_matmul(FP32(Q*a),FP32(K*a)ᵀ)`，a为明确记录的FP32 sqrt(scale)。固定matmul维度/其他步骤，保留两条控制链原始score及其与捕获score的差异；不称控制链为厂商内部路径。

### 3. D96→D128 padding：数学影响与codegen影响需分开

- Confirmed：输入96维有效，额外32维masked load为0；TTIR确实为K维128，写回D<96。Q/K/V设备stride及V offset均有实测记录；本次所有布局/输入不变检查通过。
- Inferred：正确零padding在实数算术上不改变QK；compiler选择的分块、MMAC及归约次序仍可能不同。小误差且部分fixture精确/接近精确，反对“大范围错位读取”的解释，不能证明不存在边界/codegen问题。
- 量级与直接验证：padding没有单独的实测误差贡献，不能说它解释了当前差值。
- 最小证据：先离线对照load mask/编译IR；若QK仍是嫌疑，同一explicit post-scale控制链仅改变D96与显式零扩展D128。记录两次matmul可能因维度切换而选择不同实现，因此这不是对原型padding效应的纯测量。不得把D96写成非power-of-two tl.arange并假设API支持。

### 4. Softmax max/exp/sum/normalization：可能的放大与舍入阶段

- Confirmed：源代码及缓存有row max、FP32 exp、sum及最终除法；AMDGcn文本有exp/除法相关指令。没有保存这些指令的输入/结果，静态指令不能给出实际近似误差。
- Inferred：离线两主导概率约0.529/0.471，QK变化能显著影响混合输出。在scores完全相同的前提下，普通FP32舍入通常是较小项，但本设备exp/sum/除法上界没有测过，不能据此排除Softmax独立贡献。
- 量级与直接验证：未直接量出exp、sum或概率偏差，当前没有证据把它指定为7.74e-5的主要来源。
- 最小证据：捕获同一tile的score、row max、未归一化权重E=exp(score-max)、row sum L。固定捕获score，用独立FP32 softmax和离线FP64逐阶段比较。原型没有在PV之前构造归一化P；`E/L`须标为派生诊断概率，不伪称原型原有中间张量。

### 5. Online Softmax累加与跨block合并：本样本可显著降级

- Confirmed（源码推导）：失败配置K32、BN32、非因果；每个query tile只循环一次。初始m=-inf、L=0、acc=0，因此不存在两个KV block之间的历史结果合并。该非因果缓存TTIR也没有`scf.for`；同目录另一组带循环缓存与因果特化相容。
- Inferred：多block running-max重标定/合并错误不能解释这个单block样本。首次初始化、单block的sum/acc和最终除法仍属于Softmax/PV检查范围，不能把整个Online算法判定正确。
- 量级与直接验证：尚未运行任何长序列/Decode新原型测试，不推论多block稳定性。无需为了当前失败新增长序列或改变BN。
- 最小证据：记录迭代次数、初始状态与本次L/acc；此次不添加第二个KV block，也不搜索block size。

### 6. PV累加与输出：归一化顺序仍有疑点，低精度输出转换无源码支持

- Confirmed：原型先`N=dot(E,V)`再`O=N/L`，FP32 store；不是先形成归一化P再做PV。源码和缓存没有FP16/BF16输出cast，保存输出也为FP32。不能把误差说成“转成半精度”导致。
- Inferred：先PV再除与先除再PV的FP32舍入、PV dot次序都可能贡献误差，尤其带符号V存在部分抵消。两主导值仅提示敏感性，不证明PV是根因。
- 量级与直接验证：没有相同E/L/V下的PV控制，无法独立量化这部分是否足以造成7.74e-5。最后FP32 store自身也不能解释来自哪里，因为值在store前已是FP32。
- 最小证据：保存除法前N和除法后O，固定捕获的E、L、原V，分别控制`matmul(E,V)/L`与`matmul(E/L,V)`；先固定分母，再比较PV累加，避免同时更换score/概率而混淆归因。

### 编译文件证据的限度

非因果相容缓存：`POUKVm6i9MyP8mFJtA7zApL2-12jV50-AwiGeuo7vH8`，TTIR SHA256 `e14c4c107638b009edb356036776f79c8d8fb04b5cf2d7f068e4fbbf832b4119`，AMDGcn SHA256 `5ac3408d40680e059f0bfe1821d539861e0dcbb4cb30c5b3cb5b5efeacf561c8`。该文本静态含64条`v_mmac_16x16x8_f32`，报告121 VGPR、ScratchSize0。另一组报告145 VGPR。这不是动态执行次数、占用率、吞吐、时延或数值误差测量。

它们位于同轮目录且源码位置指向该bundle，常量/控制流与两个L32特化相容；缺少逐launch到二进制的独立绑定记录，因此关联仍有证据边界。不从指令名推导厂商ISA的精确内部舍入保证，也不从ScratchSize0推断高性能。未来插桩必须保存并比较自己的IR，不能用未插桩缓存代替插桩版本的身份。

## 问题2：一次最小分段诊断的信息价值

**Inferred：值得一次，但只买“可归因的中间值”，不买新Kernel版本搜索。** 现有失败张量已保存，无须随机重造输入、加载模型或等待其他shape；单KV block同时消除了多block合并这个变量。关键未知可被一行32个score、32个未归一化权重、L、96维N/O，以及少量固定算术控制链显著收窄。

厂商Math SDPA内部观测不保证可用。未来可试一次只记录原调用、原返回值的dispatch观察方式；若只看到opaque SDPA，或需要强制decomposition/改backend才能看到中间值，立即标记“不可直接观测”。不修改native，不安装工具，不把显式QK→softmax→PV重建结果贴上“厂商内部”标签。即便受观察调用最终逐bit相同，它也仅是本次被观察调用的证据，不能倒推历史调用所有中间值相同。

诊断clone新增stores也可能改变寄存器和调度。要保持原grid/tile/launch options，并先验证全输出与未插桩原型逐bit一致、核心算术IR/顺序未变化。若无法做到，clone只算另一个实现，不能用其“实际QK”替历史原型定因。此情况下，不通过连续增加插桩版本追逐匹配。

## 问题3：比赛收益、潜力与机会成本

### Confirmed：实际工作量和已有画像

源码generation每请求先做一次prefill，之后每步只输入一个token。按四负载各跑一次、不乘batch，模型调用情况为：

| 负载B/L/G | Prefill调用 | Decode调用 | 最后一次Attention KV长度 |
|---|---:|---:|---:|
| 1/32/256 | 1 | 255 | 287 |
| 8/32/256 | 1 | 255 | 287 |
| 4/32/512 | 1 | 511 | 543 |
| 4/512/64 | 1 | 63 | 575 |

合计4次prefill、1084次decode只是调用频度，不是耗时权重。长prefill每次工作量更大；不能按调用数直接判定收益比例。单Query Decode矩阵小，且现有集成已经无mask、无SDPA外部contiguous，Flash型融合还需覆盖Python封装、输出分配和布局接入成本。

现有同一`11e27f8`集成画像为B1/B8各8个生成步骤，包含prefill、归属partial且Profiler扰动约翻倍：

| 已捕获设备累计Self，ms | B1 | B8 |
|---|---:|---:|
| MLP fc_in+fc_out | 23.758 | 31.708 |
| Attention QKV投影 | 8.267 | 9.794 |
| Attention out_proj | 4.575 | 9.444 |
| Attention直接bmm+softmax | 2.948 | 4.203 |
| Attention直接cat+copy_ | 3.666 | 6.429 |

证据为既有集成报告第4–7节及summary.json；这些类别不可当作互斥端到端预算相加。bmm合并QK与AV，mul设备归属不全，cat/copy_也混有用途，不能把全部残留时间归给SDPA，或假设FlashAttention会消除KV cat。现有Kernel/launch活动数4332/4609只支持链条碎片化线索，不证明所有host空档可回收。

### Inferred：收益潜力有限但尚未被否定

- Prefill L512是较可能从避免中间attention矩阵、减少launch获益的实际shape，但不是超长序列；当前只测过L32。Decode频繁，应采用单独路径，不能拿Prefill数值/潜在性能代替Decode证据。
- H16在B1时只有16组head并行，D96需D128 padding。现存小shape缓存的寄存器信息提示调度/资源成本需留意，不足以推导饱和度。FP32的输入、概率与accumulator占用更大，不能套用低精度FlashAttention或其他设备加速比；实际MMAC效率与带宽瓶颈仍Unknown。
- 对齐scale可能只增加寄存器内乘法；补偿归约、拆dot、重复计算则可能增加算术、寄存器或launch，物化score/probability会增加访存。还不知道修复需要哪一类成本。诊断stores产生的耗时不能拿来评判生产原型。
- 当前没有任何原型性能数据，既不能许诺收益也不能判定回退。通过数值只打开后续计时资格，不保证值得集成。
- 全局性能开发优先级仍更偏向真实输入MLP fc_in/fc_out的FP32原生GEMM及其copy/epilogue；QKV/out_proj次之，launch/布局融合也有证据。Group QKV、RoPE和custom GELU已集成，不应重复做；固定旧solution或逐模块Python切Tunable开关不应复活。GEMM候选也需要新验证，热点证据不等于已验证新实现有收益。

本次推荐给FlashAttention的资源只是一轮单样本归因；不能挤占上述方向成为无界算法开发项目。一次归因的模型加载/输入准备成本小于重新做多负载模型验收，但并未实测其时间，故下面明确设置资源上限。

## 问题4：唯一推荐、备选比较与改变条件

**推荐DIAGNOSE。** 决定依据不是“只差一个元素”，也不是“还没测速度”，而是以下组合：同次运行两次输出逐bit一致并有完整输入；小shape已完成编译执行；同轮编译文件支持收窄运算路径；本例只有单KV block；待补证据很小且可按阶段停止。一次分段诊断能决定是否存在低开销、可解释的后续修正方向，而当前离线材料无法唯一归因。

PAUSE是这次有上限诊断不能提供清晰答案时的默认退路：MLP GEMM的热点证据更强，继续多轮Flash数值搜索机会成本高。当前尚有一个廉价、明确的未完成归因动作，因此现在直接PAUSE会留下可低成本消除的重要未知。STOP没有足够证据：小范围数值失败及没有性能记录不能证明路线无价值，Decode甚至未测。

会改变决策的新证据：

- 无法忠实重放/插桩、厂商内部不可见且独立控制不能约束误差、或资源检查不通过：转PAUSE，不扩大诊断范围。
- 分段证据表明须引入FP64、降低参考精度、改变阈值/fixture、依赖安装包改动或大量额外dot/物化中间矩阵才能达标：转PAUSE；不自动改写原型。
- 证明低成本算术顺序修正能够解释差值：只可另提独立修正与原185组重验计划；不能由本次诊断直接跳到计时/模型接入。
- 将来全部原数值测试通过但真实相同stride/开销口径下无可重复净收益：有理由继续PAUSE或审议STOP，但本轮无此证据。
- 若后来取得足够同硬件实测、证明当前结构即使修复也无法提供净收益，才重新评估STOP；不能用跨设备文献替代。

## 阶段C：下一轮最小诊断计划（本轮不实施）

### 边界与输入

只用保存的失败样本，B1/H16/Q32/K32/D96、causal=False、准确原scale。优先分析`[0,10,14,16]`和Head10/Query14的全部32个Key，保留原BM16 tile的Query0–15作计算上下文。不得直接裁成Q1或只留下两个Key，因为那会改变dot/Softmax路径。

先验证归档、失败tensor和4份原源码SHA256。将CPU保存张量的逻辑FP32位模式重建到原设备stride/offset（Q/K `(49152,96,1536,1)`，V `(147456,96,4608,1)`及offset1536），按逻辑B/H/Q/D顺序核对逐bit hash并保存device metadata；不用seed重生成，不按CPU保存stride猜设备布局。所有临时文件、缓存和新日志放在持久化`data/fp32-flash-attention/`唯一新目录，不覆盖R。

### 观测点与单变量对照

| 顺序 | 观测或控制 | 要回答的问题及隔离要求 |
|---|---|---|
| 0 | 未插桩原型输出及当前Math SDPA输出各重复2次 | 与保存输出逐bit比较，确认环境/输入重放；不匹配则停止归因，不重新定义参考 |
| 1 | 原算术clone捕获U=raw QK、S=U*scale，tile为16x32 | 确定原型score形成；先过全输出逐bit忠实性和核心IR/算术顺序检查，stores产生的值标为“受观测clone”，不是自动等于历史内部值 |
| 2 | 同clone捕获max、E=exp(S-max)、L=sum(E)、N=dot(E,V)、O=N/L | 分离score、exp、sum、PV与除法；不把派生E/L当原型PV前实际P |
| 3 | 固定Q/K，显式post-scale与pre-scale的FP32 matmul控制 | 只变scale位置；记录FP32 scalar bits、布局及原始32分数；独立重建不冒称厂商内部 |
| 4（仅在QK仍不清楚时） | 固定post-scale，D96与显式零D128；必要时一个固定FP32 tree-reduction诊断控制 | 给padding/codegen及归约顺序建立对照；承认改变matmul维度可能改变算法，不能宣称只测到了零padding本身 |
| 5 | 固定捕获S，用FP32 softmax控制和FP64离线分析 | 检查max/exp/L和派生概率偏差，避免用不同score比较概率后错误归因 |
| 6 | 固定捕获E、L、原V，对照N/L与matmul(E/L,V) | 将PV归约和归一化位置分开，记录96维输出及超界坐标的有符号残差 |
| 可选一次 | 不改backend、不强制decomposition的SDPA dispatch观察 | 如能忠实观察，记为本次受观察调用；如opaque或改变路径，只报告无法直接观测，不追挖安装包 |

采用逐阶段提前退出：已得到充分、可复核的定位则不做无关控制。最多2种新编译的诊断Kernel（捕获clone + 必要的固定归约控制），不做配置搜索；最多8条固定算术控制链，每链最多重复2次，无随机seed/shape扩展。现有未插桩重放和可选一次观察单独记录。单次服务器诊断进程设15分钟墙钟资源上限（包括编译，不含用户准备及回传等待）；这是管理预算，不是Benchmark，不形成速度对比。若编译超预算，只停止本次自己启动的任务并保存日志，不影响其他作业。

### 忠实性、归因标准与产物

1. 先通过资源检查；有正式Benchmark/Profiler竞争、读取权限不足或共享分支被外部切换时停止，不杀其他进程、不安装工具、不清理工作区。
2. 原型/协议和参考源码字节不变，原始输入逐bit相同，未插桩重放与保存输出逐bit相同；否则结论只能是重放/环境不一致。
3. 插桩保持原tile/grid/dtype/options，全部输出逐bit等于未插桩版本，核心QK/PV算术IR及顺序无变化。匹配输出是必要条件，不足以单独证明每个中间位模式不变；额外IR核对和明确标签不可省略。若编译器重排而无法确认，不当作原型内部定位成功。
4. 不对中间值套用宽松新阈值来宣布原测试通过。原输出仍按冻结185组协议验收，本次只检查重放、观察来源、单变量控制及误差预算。报告应量化最早出现的差异、同输入下替换一个阶段后的有符号输出残差和剩余残差；不能只凭两条最终输出接近就认定因果，也不能把非线性误差贡献简单相加。
5. 成功含义为明确一个局部候选阶段并有忠实中间值/受控传播支持，或可靠排除候选；允许结论“仍不可分离”。不要承诺一定唯一确定厂商根因。
6. 输出`diagnostic_report.md`、输入/输出及源码/IR manifest、`scores_head10_query14.csv`（32行）、原始中间tensor、逐控制链配置/原始误差、重放和忠实性检查、环境/资源/编译/运行日志。所有派生量、独立控制和原型/厂商观察量必须有不同来源标签；诊断时间不当生产性能。

### 终止与PAUSE条件

一次有上限会话结束仍不能忠实观测或区分关键阶段；两种诊断Kernel/8条控制链/15分钟任何上限达到；需要改安装包、扩大shape/参数搜索或引入高成本补偿才能继续；出现未解释的重放漂移、权限/资源冲突：保存证据并转PAUSE。厂商opaque本身不是唯一停止理由，但若因此且控制证据不足以约束误差，不追加第二轮探索。诊断后不自动修Kernel、不重跑185组、不计时、不集成；任何下一步另行提出。

## 可单独交给Codex的下一轮任务说明

> 在`feat/fp32-flash-attention`执行本文件“阶段C”定义的一次最小分段数值诊断。先核对本文件所属提交、本地实验工作区干净状态、服务器原有状态原样保留、原型提交`ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a`和原185组协议；不创建worktree、不修改main/集成/队友分支。使用R=`data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk/`中保存的失败张量，验证归档SHA256=`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`及tensor SHA256=`9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985`，不能随机重生成。服务器仅网页访问，准备自包含命令由用户运行并回传；没有实际回传不能声称完成。资源检查先行，再做未插桩重放、忠实捕获U/S/max/E/L/N/O和最多8条固定控制链，优先Head10/Query14全部32分数及输出D16。保持原BM16/BN32/D128上下文；不裁成Q1，不把独立重建当厂商内部值，不能证明忠实性则停止。最多2种新诊断Kernel、每控制链重复2次、单次服务器诊断进程15分钟预算；所有文件在持久化新目录，不覆盖旧证据、不改原Kernel/协议/参考/依赖，不启动完整185组、Benchmark、Profiler或集成。产物和终止/PAUSE条件严格按本文件；完成后仅提交独立诊断源码与报告，不推送或合并。

## 本轮执行审计及分支竞态

本轮仅CPU读取/复核既有产物和编译文本，未运行DCU、未启动新算子测试、未做性能测试，也未修改生产/独立Kernel、冻结协议、参考或集成分支。阶段A提交成功后才进行本轮新增离线推断及决策。

需透明记录一个Git异常：阶段A提交瞬间共享checkout被外部切至`analysis/anthropic-progen2-review`，报告误落为`75a31170fdda26bc17af6183159d1cdbf0ef3204`（父提交8a0d526）。发现后在干净状态切回目标分支，只将同一报告提交为阶段A的`2c832bd`；没有回退/重写另一分支历史，因此该意外报告commit仍留在该分析分支。这是一次实际的非目标分支写入，不能将本轮概括为“完全没有写入其他分析分支”。main、integration和生产Kernel未改；需避免后续任务同时切换共享checkout。本轮不擅自对另一分支做revert/reset或清理。随后共享checkout再次切回该分析分支并有新提交；用户随后确认另一会话已结束，授权继续。阶段B/C因此在确认干净状态后切回实验分支，提交前后核对目标分支及阶段A父提交，不回退或覆盖另一会话的新提交。未创建额外worktree。
