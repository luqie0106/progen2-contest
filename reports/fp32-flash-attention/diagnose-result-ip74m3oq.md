# 单样本 DIAGNOSE 完成：score 形成顺序是主要修正方向

日期：2026-11-01。明确产物：`data/fp32-flash-attention/20261101T035354Z-diagnose-ip74m3oq/`。

**本次DIAGNOSE采集和离线复核均完成。原型的数值验收结论仍为NUMERICAL_FAILURE，不能改为PROMISING或CORRECT_BUT_SLOW。** `status.json`的`diagnostic_complete=true`表示采集完成；其INCOMPLETE保留的是全实验尚未通过数值/性能门槛的状态，不是本次采集报错。本次仅单失败样本、6条控制链，无185组重验、模型测试或性能测试。建议另行提出一个预缩放候选修正实验，不追加分段诊断搜索，也不在本轮改Kernel。

## 来源、复核与范围

- 执行代码提交：`836321ec2330c9180401d8fa1d3b39b724da5b2c`。
- 原型测试提交：`ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a`；原4份源码/协议保持原字节。
- 本次归档SHA256：`a589a30b8f4579c99ea917018a545754e5a0fa6c414ed5859e75184503bcb8d6`。归档58个文件与展开产物相同，artifact/source manifest、handoff身份与Git blob均复核通过。
- 原失败tensor SHA256：`9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985`；原失败归档SHA256：`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`。
- 服务器本次Git上下文是`feat/position-state-cache`、`e34c174eb9429f9756983f357f47f69ca677f71e`，不是历史集成HEAD。before/after完全一致，已安装源码检查通过。单样本原型从冻结bundle导入，没有加载当前checkout的模型/集成实现。
- 输入仍为B1/H16/Q32/K32/D96、causal=False、large_logits的保存张量，无随机重生成。设备Q/K stride为`(49152,96,1536,1)`，V stride为`(147456,96,4608,1)`、offset1536。逻辑FP32字节hash与原CPU保存输入对应。
- 诊断代码未变更原Kernel、参考、阈值或依赖。此次只新编译capture这一类诊断Kernel；post-scale score已经匹配，因此没有运行D128控制或tree控制。没有通过换shape或参数扩大搜索。

复核程序：[review_segmented_diagnosis.py](review_segmented_diagnosis.py)；完整计算结果：[diagnose-review-ip74m3oq.json](diagnose-review-ip74m3oq.json)。复核仅使用Python标准库，从保存的FP32字节计算，不导入Torch/Triton或运行设备算子。显式指定仓库，例如：

```bash
python3 -B reports/fp32-flash-attention/review_segmented_diagnosis.py \
  --repo /Users/hualaiwu/Documents/progen2_contest
```

原始记录定位：`replay_checks.json`、`capture_checks.json`、`ir_faithfulness.json`、`control_comparisons.json`、`input_identity.json`、`installed_identity_check.json`、`scores_head10_query14.csv`，以及对应两次`.pt`、当前编译文本和`run.log`。不以自动生成的diagnostic_report.md代替原始张量复核。

## Confirmed：重放与观测忠实性门槛通过

1. Math SDPA与未插桩原型各重放2次，完整49152个输出的位模式分别与原失败包完全相同；这不是修正后的数值通过，原单元素超界仍存在。
2. Capture两次的U/S/M/E/L/N/A和完整输出均逐bit重复，全部输出与原型一致。去除stores/中间变量绑定后的源码AST恢复为原函数；当前TTIR的30个FP32记录和LLVM的142个浮点算术签名分别匹配。
3. Capture的16个A均为0，L均为正，N的padding输出列96–127均为0，与单KV block和D96 mask相容。无跨block重标定/合并可用于解释本例。
4. 上述检查支持把数据标为“合格诊断clone观测”。它们不证明所有历史中间位模式相同，也不证明机器寄存器调度完全一致。
5. 六条控制链均执行2次，所有保存字段逐bit重复。本次控制输出只保存并比较Head10、Query0–15、D0–95，即1536个输出；score范围为该tile的16×32=512个值。**pre-scale完全匹配参考的结论仅覆盖这个保存范围，不是全模型、全部heads或185组。**

## Confirmed：score 与最终输出对照

两条独立控制的Q/K形状、stride、dtype、scale、Softmax/PV路径相同；改变的是缩放放置位置及随之产生的FP32输入/点积舍入：

- post：`S=FP32_matmul(Q,Kᵀ)*scale`，再Softmax/PV。
- pre：`S=FP32_matmul(FP32(Q*a),FP32(K*a)ᵀ)`，再同样的Softmax/PV；`a=float32(sqrt(scale))=0.319471538066864`，FP32 bits为`0x3ea391c6`。

scale仍为`0.10206206890174671`，没有改变参考精度。两条控制都是独立重建，不是厂商内部值。

| 已保存tile内比较 | 最大绝对差 | 位模式结论 |
|---|---:|---|
| capture raw U vs post控制未缩放matmul U | 0 | 512个值完全一致 |
| capture S vs post控制S | 0 | 512个值完全一致 |
| pre控制S vs capture S | 6.103515625e-5 | 不一致 |
| pre控制O vs Math SDPA参考tile | 0 | 1536个值完全一致 |
| post控制O vs Math SDPA参考tile | 7.748603820800781e-5 | 不一致 |
| post控制O vs 原型tile | 4.76837158203125e-7 | 仅剩较小差异 |

这直接说明：当前捕获的QK/score与同输入、D96的独立未缩放matmul/post-scale结果一致；额外D128 padding没有在这512个score中造成独立差异。它不证明其他shape下padding或归约顺序也无差异。

### 失败坐标的四个输出

坐标`[0,10,14,16]`（零起始）：

| 来源 | 输出 |
|---|---:|
| Math SDPA参考 / pre控制 | -0.5325984954833984 |
| 原型 / 合格capture输出 | -0.5325210690498352 |
| post控制 | -0.5325210094451904 |

原型与参考之差仍是`7.742643356323242e-5`，超过原允许值`7.662992477416992e-5`。本次没有对原185组协议作任何重新判定。

### Query14的主导分数与概率

下表概率是相应**独立控制链**的Softmax输出，不是原型PV前的张量或厂商内部P：

| Key | post S（与capture S相同） | pre S | post P | pre P |
|---|---:|---:|---:|---:|
| 1 | 148.25686645507812 | 148.25689697265625 | 0.5290694832801819 | 0.5290847420692444 |
| 21 | 148.1404571533203 | 148.1404266357422 | 0.4709304869174957 | 0.470915287733078 |

post的两分数差为`0.1164093017578125`，pre为`0.1164703369140625`，改变`6.103515625e-5`。全部32个Key的score在原CSV中保存，没有只保留这两个主导Key来计算。

以两条控制保存的FP32概率及同一V，在CPU FP64计算所有32项的`sum((P_pre-P_post)*V[...,16])`，得到`-7.740486529428863e-5`。设备上两条控制O的实际差为`-7.748603820800781e-5`，剩余残差为`-8.117291371917889e-8`。这是对保存概率差的传播核对，不是更换FP32参考，也不是厂商内部误差分解。

## Confirmed：固定上游数据后的下游对照

| 控制 | 相对原型tile的最大绝对差 | 失败坐标的有符号差 |
|---|---:|---:|
| 固定capture S，Torch Softmax后PV | 4.76837158203125e-7 | +5.960464477539063e-8 |
| 固定capture S，显式exp/sum后PV | 2.384185791015625e-7 | +5.960464477539063e-8 |
| 固定capture E/L，先PV后除 | 0 | 0 |
| 固定capture E/L，先除后PV | 2.384185791015625e-7 | +5.960464477539063e-8 |

固定E的独立PV分子N与capture有效D96列逐bit相同。固定score的独立max M和sum L也与capture逐bit相同；E的最大差为`1.4901161193847656e-8`。这些观察均限于本tile和这些控制，不能推出完整Online Softmax/长序列已正确。

因此在本样本中，仅替换Softmax实现、PV归约或归一化放置没有复现7.74e-5量级；固定score后残差较小。跨block合并没有发生，输出保持FP32；没有证据要求为本例继续扩展这两个方向的设备诊断。

## Inferred：主要差异已收窄，仍不冒称厂商路径

控制链证据支持：**score形成中“先dot后scale”与“先缩放Q/K再dot”的FP32算术顺序，是当前超界的主要修正方向**。这个说法包含operand舍入和随之改变的dot累加结果，不是说传入的scale常量错误，也不是仅凭先前FP64模型差异来定因。

支持证据组合是：U/S实际匹配post控制、pre控制O匹配参考tile、改变score后概率传播解释了输出差主要量级，以及固定score/权重后的下游差异较小。比上一次只看最终输出或FP64敏感度更有约束力。

本次dispatch尝试的records为空，`internal_values_available=false`，虽然最终输出仍逐bit匹配参考。**厂商Math SDPA内部score/P仍是opaque。** pre重建输出匹配参考不构成其native内部必然采用相同实现的直接证明，也不等于验证了厂商上游C++源码。报告保留这一限制。

## Unknown

- 厂商实际内部QK/Softmax值及精确累加次序。
- 独立Triton预缩放候选是否能保持该tile的良好结果，及其B4/B8、L512、多KV block、Decode数值表现。
- 原185组协议、模型Token一致性、四负载ABBA与全部候选净性能。
- 内部预缩放乘法带来的算术/寄存器成本；没有新增输入复制或launch的设计可能性不等于已经测到收益。

## 下一步提案：一个独立pre-scale候选，然后原协议重验

本轮不继续DIAGNOSE，不修原Kernel，不自动开始正确性或性能实验。现有证据足以提出以下**另一个阶段**的单一候选方案：

1. 保留`fp32_forward.py`及失败复现，另建独立variant文件；不接入任何集成入口。固定原scale，在host配置阶段计算并记录上述FP32 a。
2. Q/K加载后在寄存器中各乘FP32 a，再做显式IEEE FP32 dot；移除score的dot后scale。D96 mask/D128 padding、stride、causal语义、FP32 Softmax/PV和输出规则保留。Decode是另一种归约路径，不能由当前Prefill结果认定已验证；如候选覆盖Decode，也必须按原shape测试。
3. 不用外部Q/K逐次contiguous或低精度转换实现“对齐”。内部额外乘法的成本留到正确性通过后实测，不能提前宣称免费或更快。
4. 先核对保存失败样本，再从头执行原185组、原fixture/seed/阈值和FP32 Math参考，按首失败即停；不跳过非因果或large_logits，不把1536值匹配等同完整49152值或185组通过。
5. 若单候选仍有未解决数值问题，保留新证据并PAUSE，不以阈值调整或扩展变体搜索推进。只有原协议全通过，才另外讨论正常同步/全调用开销口径的微基准；模型生成和ABBA仍须另行验证。

这只是可审查的低改动修正提案，不是本轮已执行修正，也不是集成建议。原型仍处于NUMERICAL_FAILURE；当前没有新收益百分比或性能回退结论。

## Git与工作区保护

审查时共享checkout位于`feat/position-state-cache`，另一个会话存在未提交报告。本轮不切分支、不暂存或覆盖这些文件。审查文档、CPU复核程序和小型JSON使用独立临时Git索引构造，以旧HEAD校验仅定向提交到`feat/fp32-flash-attention`；临时索引不是额外worktree。提交不改变当前共享checkout、其索引或任何队友分支；不使用reset/clean/revert，不push或merge。

本轮新增计算仅为CPU离线复核，未启动新的DCU运行、控制链、Benchmark或Profiler。原始58个文件、旧失败包、缓存、Kernel及冻结协议均保持原样。
