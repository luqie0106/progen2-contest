# Pre-scale 单候选实测：原失败样本修复，全协议仍为 NUMERICAL_FAILURE

日期：2026-11-01。最终判定 **NUMERICAL_FAILURE**。原保存样本完整重放通过；冻结185组执行175组，174通过，第175组Decode失败，余10组未运行。按首失败规则停止，无参数搜索、第二候选、性能、Profiler、模型Token或ABBA测试，**不满足性能阶段门槛**。

## 执行身份与原始证据

- 实验分支：`feat/fp32-flash-attention`。
- 实测bundle提交：`4dd80604214624915a61c031f0939485ca901c1e`；候选及运行器首次提交 `194418593c59c96c7076bf2d93ea98fd6c167560`。本次104个归档文件逐字节匹配展开产物；source/artifact manifest校验通过；7份执行源码均与4dd8060对应Git blob逐字节一致。
- 设备：BW/gfx936，80 multiprocessors；Python3.10.16，Torch2.4.1，Triton3.0.0，HIP6.1.25065。scale仍为 `0.10206206890174671`；a为FP32 `0.319471538066864`，bits `0x3ea391c6`。
- 服务器共享checkout：`feat/position-state-cache`、`e34c174eb9429f9756983f357f47f69ca677f71e`，before/after相同；原9项未跟踪状态原样保留。运行来自独立bundle，不要求当前共享模型checkout等于本地HEAD。资源检查成功后才执行，六份已安装源码校验通过。未修改依赖或切换共享分支。
- 本地共享checkout复核前仍为 `feat/position-state-cache`、`985f55309cda0c405e7603c382192e5e3a93f252`，干净；报告及离线工具在独立克隆的实验分支提交。仅快进本地实验分支引用，不触碰共享索引和队友文件。
- 唯一新设备目录：`data/fp32-flash-attention/20261101T050018Z-prescale-rosmp4hn/`。大张量/缓存不加入Git。历史失败及诊断产物、原型、冻结协议、Math参考均未改动。

| 原始文件 | SHA256 |
|---|---|
| 同名 `.tar.gz` 归档 | `ba2b612e29472fe2eccde2533665ded2e366736243e83a812f881fa0031b882a` |
| `failure_tensors.pt` | `9b24ed423ecb93b2f504ebf669ec69a9da18eebf8a7f4a5ef31f178296a7abad` |
| `replay_tensors.pt` | `b2ab265cafada53069c567825925e14924124563254ce4a0a1c54caa0a5f5442` |
| `artifact_manifest.json` | `546acc9a8b1da72e709c8ed74b93ca7254cb2473a5f4ff287721a88c0ae5ddc2` |
| `correctness.jsonl` | `fe02c04f2373f579f062e86dae2e83add28274a07795194e61c616f478ba52b3` |

完整复核JSON：[prescale-result-rosmp4hn.json](prescale-result-rosmp4hn.json)；只读复核程序：[review_prescale_result.py](review_prescale_result.py)。新本地离线输出另存独立克隆的 `data/fp32-flash-attention/20261101-prescale-offline-review/review.json`，未写回设备原目录。

## 唯一候选与关键差异

沿用[设计审查](prescale_candidate.md)，独立 `fp32_prescale.py` 保留旧 `fp32_forward.py`。Prefill将Q/K加载后各乘FP32 a，再做显式IEEE FP32 dot，移除dot后scale。Decode将同样的operand预缩放放在原 `tl.sum(k*q)` 前；它仍是乘积归约，不是dot实现。

不改变Softmax、PV、Online状态合并、D96/D128 mask/padding、stride/offset、输出FP32/布局、tile、warps、stages和编译选项。没有外部Q/K contiguous/copy或低精度输入转换。两条路径遵循同一个score形成假设，不混合其他修正。

本次设备编译文本有13组特化，TTIR均出现FP32 a而没有post-scale常量；metadata保留默认IEEE、关闭fusion/flush-denorm。人工检查Q/K乘法进入Prefill dot及Decode乘积归约。TTIR未见f16/bf16/f64类型，LLVM浮点算术未见fast/reassoc/contract标记。这支持预缩放没有被简单还原成原post-scale表达式，不证明机器执行的每一个中间位模式或厂商路径相同。

K512 Decode对应 `bN50ym7xVUHUUeb2NE-XSPns7kqsPC1d_Lq0PgiuvxM__decode.ttir`，SHA256 `73c026e713a9f25afa4b5607c713d1086b295d7cb0cb2c466ad5d14f93375032`。汇编报告VGPR59、private segment0；四种Prefill特化VGPR121/145/206/230、private segment0。寄存器数不能代替性能实测，也未建立与原型所有shape的成对资源回归。

## Step 1：原保存失败样本，全49152输出通过

重放使用原失败文件中的FP32 Q/K/V，不用seed生成。离线再次按逻辑B/H/Q/D字节比较新保存输入和旧文件，Q/K/V均逐bit相同；新Math参考与旧保存参考逐bit相同。设备记录确认原Q/K stride `(49152,96,1536,1)`、offset0，V stride `(147456,96,4608,1)`、offset1536；输出 `(1,16,32,96)`、stride `(49152,3072,96,1)`、FP32。

| 检查 | 结果 |
|---|---|
| shape/dtype/stride、finite、输入未改 | 全通过 |
| 两次候选输出及两次Math参考 | 分别逐bit相同 |
| 全49152值最大绝对误差 | `4.76837158203125e-7`，位置 `[0,0,24,11]` |
| 最大相对误差，分母下限1e-3 | `2.063240946714191e-5` |
| RMS error / 固定界限 | `3.5957350696110564e-8` / `1e-5` |
| 超界数量 | `0/49152` |
| 原坐标 `[0,10,14,16]` 候选 / 参考 | `-0.5325983762741089` / `-0.5325984954833984` |
| 原坐标误差 / 固定允许值 | `1.1920928955078125e-7` / `7.662992477416992e-5` |

原坐标误差由历史 `7.742643356323242e-5` 降为约 `1.19e-7`。这证实本候选解决了原保存样本的输出验收失败；不是逐bit参考匹配，也不是直接捕获候选score来证明其与独立控制/厂商内部score相同。

## Step 2：175组记录，首次失败停止

原37个shape/mask×5 fixture、seed、FP32 Math参考、逐元素与RMS阈值、检查顺序均保持冻结。独立检查记录前缀顺序及seed，未跳过测试。

| 路径 | 执行 | 通过 | 失败 | 未运行 |
|---|---:|---:|---:|---:|
| Prefill | 60 | 60 | 0 | 0 |
| Decode | 115 | 114 | 1 | 10 |
| 总计 | 175 | 174 | 1 | 10 |

Prefill覆盖全部B1/B4/B8、L32/L512、causal/unmasked及5个fixture。Decode覆盖B1、B4的全部原组合（包括B4/K575），B8测试到K512 large_logits失败；B8/K513与K544的各5个fixture未运行。局部覆盖不能替代185组全通过。

首次失败为ordinal174，即第175组：`B8/H16/Q1/K512/D96`，causal=False、全部KV可见，`large_logits`，seed20261101。输出总12288值。

| 失败组指标 | 结果 |
|---|---|
| 最大绝对误差 | `7.677078247070312e-5` |
| 最大绝对误差位置 | `[4,7,0,95]` |
| 此处候选 / 参考 | `-1.667550802230835` / `-1.6676275730133057` |
| 最大相对误差，分母下限1e-3 | `0.009621551726013422`，位置 `[2,15,0,67]` |
| 仅 abs(reference)>=1e-3 的最大相对误差 | `0.006284441795608958` |
| RMS error / 固定界限 | `4.656087842559886e-6` / `1e-5`，通过 |
| 唯一超界位置 | `[7,12,0,8]` |
| 超界候选 / 参考 | `0.2100752890110016` / `0.2101408839225769` |
| 此处绝对误差 / 允许值 | `6.559491157531738e-5` / `6.050704419612885e-5` |
| 最大误差/允许值 | `1.0840871909508025`，超过约8.41% |
| 超界数 | `1/12288` |
| finite、输入保持、重复逐bit、输出布局 | 全通过 |

**最大绝对误差位置不是超界位置。** 阈值随参考幅度变化，不能仅看最大绝对误差坐标判断验收。RMS通过和仅1元素超界均不能覆盖逐元素失败。

在已执行175组记录中，最大绝对误差和最大RMS都是本失败组上述值；全记录最大的floor相对误差为 `0.026880603400059044`。相对误差是描述指标，未另设或放宽协议门槛。成功组按原框架仅保存指标，离线未声称重新计算它们未保存的全部输出；重放和失败输出则从原始FP32字节完整复算。

## 新失败的技术判断与证据边界

Confirmed：Decode失败发生在预缩放确实保留的代码路径，其余布局/finite/确定性门槛正常。因此“修复原score放置就足以通过整个Forward”这一充分性假设已被本次验收否定。

不能确认这是预缩放新引入的回归：原型首轮在第10组Prefill停止，从未测试这份B8/K512 Decode输入；此次也没有保存同输入旧post-scale Decode输出、实际设备score、Softmax或Online分块状态。失败可能涉及Decode乘积/树归约与Math归约差异、score舍入敏感性、exp/PV或16个KV block合并；本轮不能唯一归因。不同key分布也不支持直接把旧tile诊断套到这里。

只对已保存超界行做CPU FP64辅助分析（不运行新的设备控制或候选）：所有512个Key中主导Key106/416，预缩放operand后用FP64归约/Softmax/PV的概率约0.688624/0.311127，对应V约-0.831239/2.514596。该模型输出 `0.2100764137585042`，候选相对它为 `-1.1247475e-6`，参考相对它为 `+6.4470164e-5`。未缩放operand的FP64模型输出 `0.21007377816874498`。

这些模型只说明同一FP32输入在不同数值路径下存在敏感差异，且候选可以比Math参考更接近某个FP64模型，**不代表Math参考错误，不证明设备score差是根因，更不构成更换参考或放宽标准的理由**。协议目标是同设备FP32 Math SDPA，仍须判失败。

新数值风险已经表现为“局部修复不足以确保Decode验收”；是否由pre-scale独立引入仍未知。编译/寄存器成本有静态资料，净性能和模型Token行为仍完全未知。

## 离线工具修正、复核方法和下一步

初版离线复核器借用单tile诊断读取器，其单storage限制为200万元素，不能读取本轮每个6291456元素的K/V。此次仅修改 `review_prescale.py` 的CPU受限读取器：上限800万元素，仍只允许FP32 storage、tensor重建和OrderedDict，校验尺寸/offset/stride/字节数，并用array及storage cache避免不必要内存展开。未修改任何候选、运行器、阈值或历史读取器；这不是新增数值变体。新复核程序完成大storage读取及全失败输出复算。

在包含设备产物的仓库可运行：

```bash
python3 -B experiments/fp32_flash_attention/check_prescale_host.py
python3 -B experiments/fp32_flash_attention/review_prescale.py \
  data/fp32-flash-attention/20261101T050018Z-prescale-rosmp4hn
python3 -B reports/fp32-flash-attention/review_prescale_result.py \
  data/fp32-flash-attention/20261101T050018Z-prescale-rosmp4hn
```

程序仅CPU读取/复核，不进行Benchmark、Profiler或设备算子执行；最后一条输出完整报告JSON。历史设计报告保留其“当时未测”状态，本报告为实测后的结论，不覆盖旧文档或原始产物。

独立建议：**暂停FP32 FlashAttention，优先回到已有热点证据支持的MLP/GEMM方向。** 此前diagnose约束下的一次低侵入候选已完成验证，原问题修复而全协议仍失败；继续修Decode将需要另一个归约/合并假设和新设备诊断，超出本轮单候选边界。不因174组通过而追加搜索，也不判定FP32 Flash永久不可行。

当前唯一推荐动作是上述PAUSE与方向切换；具体MLP/GEMM新实验另行立项，本文不自动实施。若未来另外批准重启，应从本次保存的Decode失败样本建立归因，而非直接更换Kernel参数。

如果未来某个候选确实185组全部通过，下一轮最有信息价值的性能测量仍是实际stride/offset、包含封装及输出分配的Prefill/Decode算子净耗时相对Math SDPA对照；当前不具备执行资格，更不允许集成或模型ABBA。
