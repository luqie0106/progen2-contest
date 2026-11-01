# ProGen2 FP32 FlashAttention 首轮数值验证归档

日期：2026-11-01。阶段 A 归档；数值结论：**NUMERICAL_FAILURE**。

## 目的、范围与证据索引

探索独立 Triton FP32 FlashAttention Forward 在 BW/gfx936 上能否满足当前 Math SDPA 的算子数值标准，之后才有资格测量净性能。本轮仅测试独立算子；未接入 `qkv_fp32_optimized`，未运行完整模型、Token 一致性、Benchmark、Profiler 或性能微基准。

本文整理已有结论，不覆盖历史报告，也不产生新设备测量。原始详细报告保留于[首轮失败报告](../../experiments/fp32_flash_attention/NUMERICAL_FAILURE.md)，此前[兼容性收尾](../../experiments/fp32_flash_attention/STAGE1_COMPLETE.md)和[冻结协议](../../experiments/fp32_flash_attention/NUMERICAL_PROTOCOL.md)保持原样。以下相对路径均以仓库根目录为起点：

| 证据 | 路径及用途 |
|---|---|
| R：本次设备产物 | `data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk/` |
| R/config.json | 环境运行时版本、设备属性、scale、37个shape/mask组合、5个fixture及编译选项 |
| R/status.json、active_case.json、run.log | 首次失败、停止位置、无计时记录 |
| R/correctness.jsonl | 按顺序保存的10条数值记录，最后一条失败 |
| R/failure_tensors.pt | 同一失败样本的Q/K/V、FP32参考、原型及重复输出 |
| R/handoff_identity.json、source_manifest.json | 测试源码身份及4个文件的SHA256 |
| R/preflight.json、device_ownership.json、installed_hashes.json | 服务器HEAD/状态、资源快照及已安装源码身份 |
| E：离线复核 | `experiments/fp32_flash_attention/numerical_failure_review.json` |
| 复核程序 | `experiments/fp32_flash_attention/review_numerical_failure.py`，仅Python标准库 |
| 早期版本元数据 | `data/fp32-flash-attention/20261031T152707Z-readonly-8g9h3pd_/environment.json` |

R的同名`.tar.gz`归档SHA256为：

`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`

归档16个文件与已解压产物相同；复核程序从保存的FP32字节重新计算误差。原始大张量、服务器归档和编译缓存仅在忽略的`data/`中保留，不进入本次Git提交。

## Confirmed：源码和环境身份

| 身份 | 值及证据 |
|---|---|
| 实验分支 | `feat/fp32-flash-attention` |
| 实验起点 | `8a0d526b5f7ce49a30736d05c841aee093e30c01` |
| 测试源码提交 | `ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a`；R/handoff_identity.json及Git blob复核 |
| 原有失败审查提交 | `ab1cdc31fc7a4e45cd6c0d6759a0bee09ce16d83`；本文保留其历史文档 |
| 服务器集成HEAD | `11e27f85bf3e64202c0e3772bf19571eae762a28`；R/preflight.json |
| 设备 | BW，`gfx936:sramecc+:xnack-`，80个multiprocessor，属性显示65520MB；R/config.json |
| Python | 早期采集记录为3.10.16；本轮交付命令指定`/opt/conda/bin/python`；不是本次重新采集的完整Python版本字符串 |
| 运行时字符串 | Torch2.4.1、Triton3.0.0、HIP6.1.25065；R/config.json |
| 厂商包元数据 | 早期采集：Torch2.4.1+das.opt2.dtk2504、Triton3.0.0+das.opt4.dtk2504、FlashAttention2.6.1+das.opt4.dtk2504；不将包元数据与运行时短版本混为一谈 |
| 输入/输出和模型约束 | FP32，H16/D96，dropout0，无外部/head mask；R和此前布局记录 |
| scale | Python float `0.10206206890174671`，hex `0x1.a20bd60185886p-4`；R/config.json |

复核的4份源文件是`fp32_forward.py`、`run_correctness.py`、`probe_layout.py`和`NUMERICAL_PROTOCOL.md`。R中各文件的字节、SHA256及`ded495f`内对应Git blob一致。服务器原有12个未跟踪路径被保留；没有服务器分支切换、清理或对安装包的修改。资源快照只覆盖可见进程命名空间，不代表整机排他预约。

## Confirmed：原型实际计算路径

源码：[fp32_forward.py](../../experiments/fp32_flash_attention/fp32_forward.py)。Prefill以BM16、BN32、Dpad128、4 warps、1 stage执行，明确`input_precision='ieee'`，launch选项为`enable_fp_fusion=False`、`allow_flush_denorm=False`，不据此声称dot内部没有FMA。Q/K/V分别使用自身的batch/head/sequence/dimension stride，加载/写回只允许D<96；指针本身已含view offset，不重复添加偏移。

Prefill的源码顺序为：`s=FP32_dot(Qpad,Kpad)*scale`；更新running max；FP32 `exp(s-max)`、old-max rescale；FP32 PV dot更新accumulator及概率和；最后除以normalizer并写FP32输出。它没有低精度输入转换或外部逐次contiguous/copy。

独立Decode源码使用Q=1、全部KV可见的分块乘积归约/Online Softmax，不填充为多Query dot；本轮尚未触达该分支，不能宣称其完成编译或正确性验证。无Backward、autotuning或安装版FlashAttention接口调用。

失败样本采用实测Prefill布局：Q/K stride为`(49152,96,1536,1)`，offset0；V stride为`(147456,96,4608,1)`，offset1536；输出形状`(1,16,32,96)`、stride`(49152,3072,96,1)`。证据为R最后一条JSONL。保存到CPU的失败张量可能重新排布，离线读取器使用保存的stride，不能用CPU张量的stride替代设备原始stride。

## Confirmed：冻结协议及执行进度

完整协议以测试提交中的原文件为准，SHA256：`8400467c49c89e6b5a977d52120b3e85e842334fea4fdad854d379cb625a2aec`。验收参考始终为同设备FP32 Math SDPA，固定相同Q/K/V、scale、mask、dropout0。

- 37个shape/mask组合：B1/4/8；Prefill L32/512分别测试causal和有效无mask路径；Decode Q1、K32/33/64/128/256/512/513/544，另有B4/K575，全部KV可见。
- 5个fixture：两个固定seed的Gaussian、零Q/K、近均匀logits、Gaussian Q/K乘8的large_logits；共185组。输入保持FP32。
- 所有元素必须满足`abs(candidate-reference) <= 5e-5 + 5e-5*abs(reference)`，同时满足`RMS(error) <= 1e-5*max(1,RMS(reference))`。
- 还须通过shape/dtype/stride、finite、输入不变和同输入两次原型输出逐bit一致检查。输出NaN初始化，未使用投影存储区域NaN填充，以辅助发现漏写/误读。
- 指标用保存的FP32输出在CPU FP64中计算，不改变FP32验收参考。相对误差分母下限为1e-3，并另报`abs(reference)>=1e-3`范围的最大相对误差。
- 首次失败即停止；阈值、fixture、参考精度和mask规则不得在失败后改变。

本次R共有10条记录：**9通过、1失败、175未运行**。前5条为B1/L32 causal的5个fixture；接着4个无mask fixture通过，第10条无mask large_logits失败。L512、B4/B8及全部Decode均未运行。不能写成185组通过，也不能将B1/L32局部编译执行扩展成完整Forward支持。

## Confirmed：首次失败完整结果

配置：B1/H16/Q32/K32/D96，`causal=False`，`fixture=large_logits`，seed20261101；JSONL的ordinal9表示第10条，不是已通过10条。

| 数值/检查 | 结果 | 原始依据 |
|---|---:|---|
| 最大绝对误差位置，零起始B/H/Q/D | `[0,10,14,16]` | R/JSONL最后一条及E |
| 原型输出 | -0.5325210690498352 | 保存张量及E/violations |
| Math SDPA参考 | -0.5325984954833984 | 同上 |
| 最大绝对误差 | 7.742643356323242e-5 | 同上 |
| 对应允许误差 | 7.662992477416992e-5 | 原阈值公式及上述参考值 |
| 误差/允许值 | 1.0103942264253793 | E/max_tolerance_ratio |
| 超界元素 | 1/49152 | 保存张量全元素复核 |
| RMS error | 2.3486981732473786e-6 | R/JSONL和E |
| 本样本RMS界限 | 1e-5 | R/JSONL；reference RMS=0.9939851970718989 |
| 最大相对误差 | 0.012769372102240118 | R/JSONL；带1e-3分母下限，两种相对指标此处相等 |
| 最大相对误差位置 | `[0,11,23,65]` | R/JSONL和E |
| 该处参考/原型 | -0.0017829833086580038 / -0.0017602157313376665 | E及保存张量 |
| shape/dtype/stride、finite、输入保持 | 全部通过 | R/JSONL |
| 重复执行 | 逐bit相同 | R/JSONL及保存张量独立复核 |

**RMS通过不代表逐元素误差通过。只超界1个元素也不能放宽阈值。** 本样本仍为失败，测试按协议停止；`timing_run=false`，没有任何候选/Math SDPA耗时对照，不能宣称加速或回退。

## Confirmed：已有FP64离线诊断

E中两个诊断模型都复用保存的FP32 Q/K/V，均采用FP64 dot/exp/PV。模型一在未缩放dot后乘准确scale；模型二先将Q/K分别乘`float32(sqrt(scale))`并舍入FP32，再进行FP64运算。它们不是新的验收参考，也不是厂商内部中间值。

| 超界坐标的诊断量 | 模型一 | 模型二 |
|---|---:|---:|
| 输出 | -0.532570381656694 | -0.5325685487524505 |
| 保存的参考对该模型的绝对差 | 2.8113826704423417e-5 | 2.9946730947916222e-5 |
| 保存的原型对该模型的绝对差 | 4.9312606858809005e-5 | 4.74797026153162e-5 |

模型一的Query14/Head10主导Key为1和21，其score为148.2568998610273、148.14045162774076，概率为0.5290792057801254、0.47092079421966754；分数间隔为0.11644823328654752。证据均在E/diagnostic_models[0]/worst_row。所有这些score/概率是离线诊断模型值，不是目标Kernel或厂商SDPA实测内部值。

## Inferred：已有根因分析的边界

已测普通Gaussian、零QK和近均匀fixture误差较小，large_logits误差较大，与FP32点积/归约/缩放舍入被相近主导分数放大相容。exp近似、归一化、padding改变归约顺序和PV累加仍可能贡献误差；不能由FP64模型的差异单独认定根因。

原有源码审查记录指出，上游PyTorch2.4.1 Math路径先缩放Q/K再matmul，独立原型先dot再乘scale。这个上游事实及出处保留在[历史失败报告](../../experiments/fp32_flash_attention/NUMERICAL_FAILURE.md#inferred)；厂商native构建的精确实现尚未取得，不能将上游路径直接认定为服务器实际执行路径。两个离线模型也未分离真实FP32累加、exp和PV的贡献。

## Unknown、停止原因与后续建议

Unknown包括实际QK/Softmax/normalizer/PV中间值、厂商native归约顺序、Decode编译和数值表现、未运行175组结果，以及任何净性能或模型收益。逐bit重复仅说明当前实现可重复，不能证明与参考计算等价。

性能测试的前置门槛是原185组全部通过；当前不满足，因此不进行计时、参数搜索、模型接入或合并。**本次失败不等于FP32 FlashAttention不可行；未测性能也不等于有收益或性能回退。**

已有建议仅是：如未来决定继续，应优先重放同一失败样本，分离QK、scale、Softmax和PV证据，保留诊断/未插桩代码区别。任何修正都必须保持原协议，从头重新验收；阶段B/C的选择在本报告提交成功后另行分析并独立提交，本文不预先指定决策。

## 复核方式与本次归档检查

在仓库根目录运行下列**CPU离线审查**即可；它读取已有文件，不启动新算子测试或设备进程：

```bash
python3 -B experiments/fp32_flash_attention/review_numerical_failure.py \
  data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk
```

本次已复核：归档SHA256及16文件对应关系；4份源码的manifest、handoff身份及`ded495f` Git blob；保存张量的finite、逐bit重复、全元素超界计数和误差；FP64诊断输出；审查结果经JSON序列化归一化后与已有E完全相等。元组/list的序列化差异不当作数值差异。本次检查只使用Python标准库，没有导入Torch/Triton。

阶段A提交仅新增本文，历史报告、原型、冻结协议、参考、集成分支和原始产物均不变；提交号以Git历史中本文件首次加入的提交为准，避免自引用的提交哈希。
