# FP32 FlashAttention 单候选预缩放：设计审查与执行交付

日期：2026-11-01。候选状态 **CANDIDATE_NOT_TESTED**。设备验证受当前环境限制，尚未执行；原型仍为 **NUMERICAL_FAILURE**。本轮候选重放0次、185组执行0组，所有候选误差、RMS、超界数量及首次失败位置均未知。没有性能、Profiler、模型、Token或ABBA运行，不满足性能阶段门槛。

## 源码、隔离与证据身份

- 实验分支实际最新起点：`403dfa7f1bf5fae94b730fb8bad2e4f0cf1bb338`，已包含最新 `diagnose-result-ip74m3oq.md` 和 `diagnose-review-ip74m3oq.json`；不能把旧 `next_step_decision.md` 的“尚未DIAGNOSE”当成当前状态。
- 原型：`ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a`；DIAGNOSE执行：`836321ec2330c9180401d8fa1d3b39b724da5b2c`。
- 候选及运行器首次提交：`194418593c59c96c7076bf2d93ea98fd6c167560`。交付包另外记录生成时的完整HEAD、分支和每份源码SHA256；实际执行字节必须与包身份相符。
- 共享仓库审查时为 `/Users/hualaiwu/Documents/progen2_contest`，`feat/position-state-cache`、`985f553`，状态干净。采用 `git clone --no-hardlinks --no-checkout` 建立独立仓库于本聊天 `work/repo`，在其中检出并提交 `feat/fp32-flash-attention`。未切换共享checkout、改其索引或修改队友文件。未push、merge、reset、clean、revert或删除文件。
- 本地macOS15.8.1/ARM64，没有Torch、Triton或DCU。现有服务器路径是 `/root/progen2-contest`，解析到持久化home；本会话没有直接DCU连接。使用用户网页终端的自包含交付方式，无需push/pull未发布代码，无需切服务器分支或安装依赖。

原型、冻结协议、原运行器、Math参考、集成入口和历史报告均保持原字节。`check_prescale_host.py`校验原四文件SHA256，并通过AST反变换核对单一候选差异及冻结循环完整性。

## 独立复核与单一方案选择

完整阅读首轮失败报告、下一步决策、分段报告/JSON、冻结协议、原型、原运行器、布局/资源和诊断源码；重新运行标准库离线复核程序，检查58个归档文件、输入/输出、IR身份及控制传播。复核仍得到：捕获QK/score匹配post-scale；pre-scale独立控制仅在保存tile的1536个输出匹配参考；score gap改变 `6.103515625e-5`，概率差传播解释约 `7.74e-5` 输出差。厂商内部score仍不可见。

选择唯一候选 `experiments/fp32_flash_attention/fp32_prescale.py`：Q/K在加载和mask零填充之后，分别在寄存器中乘FP32 `a`，之后直接形成score，去除末尾scale乘法。host以标准库 `sqrt`、float32 pack/unpack得到 `a=0.319471538066864`，bits `0x3ea391c6`。通过 `tl.full((), A, tl.float32)` 明确常量类型；无外部Q/K复制或低精度转换。此处host double用于计算配置常量，不参与设备张量数学。

选择依据是已有受控实测针对score形成顺序提供了直接约束；相同score下Softmax/PV残差小。尚无证据支持比直接预缩放更合理的单一修正。修改exp、PV归一化位置、dot分解或tile会混合独立假设，因此不加入。

## Prefill/Decode路径与保持的行为

| 路径 | 原型 | 候选 | 保持部分 |
|---|---|---|---|
| Prefill QK | `tl.dot(q,k, input_precision='ieee', out_dtype=fp32)*scale` | `dot(fp32(q*a),fp32(k*a))`，仍显式IEEE | BM16/BN32/DP128，原grid、mask、循环边界 |
| Decode QK | `tl.sum(k*q,axis=1)*scale` | `tl.sum(fp32(k*a)*fp32(q*a),axis=1)` | Q1、全部KV可见、BN32、原归约结构 |
| Prefill Softmax/PV | running max、exp、旧acc重标定、FP32 IEEE dot(E,V)、最后除L | 原样 | 不提前构造P、不更换exp/sum/div |
| Decode Softmax/PV | running max/exp/sum、`sum(E*V,axis=0)`、最后除L | 原样 | 不改为多Query dot、不增加causal mask |

IEEE FP32 dot表示输入保持FP32、明确请求IEEE输入精度、输出FP32；不表示FP64累加、精确实数结果、与任意BLAS归约相同或不存在硬件FMA。原gfx936 Prefill缓存出现FP32 MMAC指令，只能证明原编译特化；Decode没有dot调用，不能称它已通过IEEE dot验收。

Q/K/V独立stride、指针自带offset、D96有效区/D128补零、KV/query边界和causal判断均原样。输出仍为独立连续FP32 BHQD，保留形状/设备/别名/梯度参数检查及NaN初始化输出验证。num_warps4、num_stages1、enable_fp_fusion=False、allow_flush_denorm=False、reorder_instr0均原样。

Prefill与Decode共享同一个“改变score缩放位置”假设，但因dot与乘积归约结构不同分别实现；任何Prefill结果不外推到Decode。源码覆盖两者，实测覆盖两者均为0。

## 编译和新的数值风险

额外FP32乘法改变operand舍入及score误差分布，这是候选目的，也可能使其他large_logits配置变差。Decode原有乘积/树归约与厂商Math归约仍可能不同，多block Online合并也没有被原tile控制验证。padding零乘有限正a仍为零，但代码生成可能因新SSA值、寄存器活跃区间而改变调度/寄存器数，甚至影响dot lowering。关闭fp fusion并不自动证明所有编译阶段保持想定顺序。

因此不能仅凭源代码宣布真正解决了原score差异；当前只能确认源代码取消了post-scale表达式。交付运行保留当前TTIR/TTGIR/LLVM/AMDGcn/元数据及hash，回传后应复核Q/K到score的乘法位置、IEEE dot类型和资源元数据。没有添加候选插桩或其他控制变体；最终输出通过也不能证明厂商内部score逐bit相同。

## 执行门槛与工具

`run_prescale.py`最大限度复用原运行器，独立文件保留旧运行复现。结构检查确认 `cases/make_inputs/describe/capture_log` 相同；去除候选import、资源前缀替换、重放门槛和来源字段后，完整execute AST相同。误差函数只新增超界计数。原37×5集合、检查顺序、seed、FP32参考及阈值保持冻结。

1. 校验bundle所有源码、冻结四文件和原失败tensor SHA256；记录Git HEAD/branch/status和host环境。导入Torch前复用DIAGNOSE的只读资源门槛，检查进程、HCU利用率和device handles。资源冲突/权限不足即BLOCKED，不杀任务。仍核验原六份已安装源码及HIP/gfx936/default dtype，不要求无关共享模型文件与历史集成一致。
2. 从保存的原FP32 tensor加载Q/K/V，恢复Q/K stride `(49152,96,1536,1)`、offset0和V stride `(147456,96,4608,1)`、offset1536；不用fixture生成重放输入。先逐bit检查输入并记录逻辑hash。
3. 同一FP32 Math参考两次并核对保存参考；两次候选执行。检查全部49152个输出的shape/dtype/stride、finite、输入保持和输出逐bit重复。报告原坐标 `[0,10,14,16]`、最大绝对/相对误差、RMS、超界数量。保存完整 `replay_tensors.pt/replay.json`。参考漂移为BLOCKED，候选不满足冻结标准为NUMERICAL_FAILURE，均不进入185组。
4. 只有重放全部通过才执行冻结185组，首次失败立即停止。保存 `correctness.jsonl/active_case.json`、失败Q/K/V/参考/候选/重复输出。L512、非因果、large_logits、B4/B8、全部Decode均在原集合内。全部通过才写 `NUMERICALLY_ACCEPTED_PER_PROTOCOL`。
5. 记录执行后Git身份；发生变化则将可信执行结论阻断为BLOCKED。所有临时文件和缓存都放在持久化data的唯一新目录。完整cache保留原地，返回归档包含源码、日志、JSON、重放/失败张量及编译文本。没有Benchmark/Profiler/模型调用或autotuning。

服务器状态记录只覆盖可见进程命名空间，不保证整机独占；before/after相同也不能排除中间短暂变化。但算术源码完全由独立、checksum校验的bundle导入，共享checkout无论在哪个分支都不作为候选导入路径。

## 实际结果与原始产物

| 项目 | 本轮候选结果 |
|---|---|
| 保存失败样本重放 | 0次；未测 |
| 全部49152输出/原超界坐标 | 未测 |
| 最大绝对误差、相对误差、RMS、超界数量 | 未知 |
| 冻结185组 | 0执行、0通过、185未执行 |
| 首次失败配置/位置 | 未知 |
| Prefill/Decode设备编译与正确性 | 均未验证 |
| 性能阶段条件 | 未满足 |

旧原型第10组失败、1/49152元素超界、最大绝对误差 `7.742643356323242e-5`、RMS `2.3486981732473786e-6` 仅是历史证据，绝不是本候选测量。

原数据仍在共享仓库忽略目录：

- `data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk/`；归档SHA256 `43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`；tensor SHA256 `9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985`。
- `data/fp32-flash-attention/20261101T035354Z-diagnose-ip74m3oq/`；归档SHA256 `a589a30b8f4579c99ea917018a545754e5a0fa6c414ed5859e75184503bcb8d6`。
- 本轮本地复核位于独立克隆 `data/fp32-flash-attention/20261101T045351Z-prescale-host-ijfd0ap4/`，没有新设备产物。`independent_diagnosis_review.json` SHA256 `cf873809a7ceb9dd3d730def140cccb287664d1a0741b1964ecace474e28bd58`；`host_checks.txt` SHA256 `e5ce450e5c0a36611f21cd4644f105c6651d18f75d78802ef2ac8d5ebd6a9bc3`；附manifest及identity。

复核命令（CPU）：

```bash
python3 -B experiments/fp32_flash_attention/check_prescale_host.py
python3 -B reports/fp32-flash-attention/review_segmented_diagnosis.py --repo /Users/hualaiwu/Documents/progen2_contest
python3 -B experiments/fp32_flash_attention/review_prescale.py <本轮明确回传目录>
```

最后一条在实际产物回传后才可运行：核验manifest/源码身份/Git before-after、从保存FP32字节复算重放和失败输出误差，核对case顺序、seed、首失败停止和全部185门槛。成功组沿用原框架只保存指标，不保存每组大张量，此复核不会虚称对未保存成功输出重新计算。

## 执行交付与独立判断

先在干净实验分支生成：

```bash
python3 -B experiments/fp32_flash_attention/make_prescale_handoff.py --output <交付目录>/run_prescale_server.sh
```

生成的完整命令进入 `/root/progen2-contest`、检查状态和持久化路径、创建独立 `prescale-bundle.*`、校验并展开已提交源码，使用 `/opt/conda/bin/python -B` 运行。代码尚未push，不能用远端pull取得本次实现；bundle就是精确的源码交付，不修改服务器checkout。将完整脚本粘贴到现有网页终端执行，回传最后打印的ARCHIVE及SHA256；运行目录为新建 `data/fp32-flash-attention/<UTC>-prescale-*`。运行前不要为本实验安装依赖或停止其他任务。

Confirmed：已有诊断支持score放置是主要方向；独立候选和冻结门槛工具已实现且本地结构检查通过。Inferred：这是现有证据支持的最低侵入单一验证，值得完成一次受限正确性尝试。Unknown：是否真正消除原输出失败、是否引入其他误差、目标编译寄存器变化、Decode/长序列结果、模型及性能收益。

若185组全过，最有信息价值的下一轮性能提案是**相同实际stride/offset、包含输出分配和Python封装开销的算子净耗时对比**，分别覆盖Prefill L32/L512和Decode B1/B8的代表KV长度，以Math SDPA为对照，预热编译后同步测量并重复交错次序；先不做Profiler或整模型ABBA。这里只提出，未执行，仍需另行批准。

投入判断：值得完成这一已被诊断约束的低成本候选验收，不值得在失败后无界搜索。全局性能优先级仍偏向MLP/GEMM，依据是既有画像中MLP开销更大，而不是已经证明Flash无收益；既有Profiler累计时间不可直接当端到端占比。

**当前唯一推荐动作：执行本交付包的一次“保存输入重放→仅通过后原185组”验证并回传原始产物。** 任一失败后保存并暂停，不改阈值、不追加变体。无实测前不宣布修复成功，也不进入性能或集成。
