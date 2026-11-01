# 有上限的单失败样本分段诊断

依据决策提交`bec5c98f2cb5056204523639f5343c1c1920ae43`。此目录只增加诊断代码；原`fp32_forward.py`、185组协议、参考和集成均保持不变。当前原数值结论仍是NUMERICAL_FAILURE。没有设备回传前，不宣称诊断完成。

## 固定范围

原样本`20261101T014445Z-correctness-t8v7b9hk/failure_tensors.pt`，归档SHA256`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`，tensor SHA256`9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985`。不调用随机生成，不加载模型。

重建B1/H16/Q32/K32/D96原始设备布局和非零V offset，逻辑FP32字节逐bit核对。保持BM16/BN32/D128、原grid和编译options；捕获Head10的Query0–15、全部32个Key，重点看Query14、输出D16，不裁成Q1或只保留两个主导Key。

## 顺序和停止门槛

1. 在导入Torch前核验样本/原源码、资源和服务器Git状态。`resource_preflight.py`的函数体与冻结布局探针中资源检查部分AST相同，保留只读proc-fd/进程/利用率检查，不执行布局探针末尾的整仓模型源码校验。这个独立回放不导入当前checkout的QKV/模型文件，因此不要求它们在当前分支存在；执行身份由冻结bundle和失败样本校验提供。已安装库的原哈希及逐bit重放门槛仍须通过。不需要fuser，不安装软件。已有服务器未跟踪文件原样记录，不切服务器分支。
2. 当前Math SDPA和未改原型各重放2次，必须与保存的完整输出逐bit相同；否则PAUSE并保留证据，不继续归因。
3. `build_capture.py`用AST从原型构建另一个命名的store-only clone；仅将dot*scale表达式绑定到raw变量并增加stores，去除这些插桩后AST必须恢复原函数。原文件不改。
4. clone重复2次，捕获U(raw QK)、S(实际score)、M(max)、E(未归一化exp)、L(sum)、N(除法前PV)、A(old-state rescale)。O来自原样输出。完整输出须逐bit匹配原型，捕获字段也须重复一致。新会话实际编译文件会保存到本次产物，不能用历史缓存代替。
5. 保守比较TTIR的FP32操作/依赖/顺序及LLVM浮点算术opcode/type/constant序列，并保存文本。任一不匹配即PAUSE，不追逐新插桩版本。该自动检查不是机器调度完全相同的证明；即使通过，数据仍标为“合格诊断clone”，不冒称历史调用所有中间位模式。
6. 只在上述门槛通过后执行固定控制链，各重复2次；最多8条，无搜索。所有中间控制值保持FP32，CPU FP64只用于误差计算，不改原验收参考。

控制链：post-scale D96、pre-scale D96；如其score均未逐bit匹配capture，补post-scale D128。之后固定捕获S对照softmax和显式exp/sum/PV；固定捕获E/L对照先PV后除与先除后PV。如QK仍不能被上述控制匹配，最后补一次固定tree-reduction控制。最多新编译2类诊断Kernel：capture clone及可选tree；原型重放属于既有源码，不是新候选搜索。pre-scale控制中的U仅表示该控制的matmul输出，不是未缩放raw QK；其配置/FP32 scalar bits会记录。

可选一次TorchDispatchMode观察当前Math调用，只记录原调用结果，不强制decomposition、不改backend。opaque、API不可用、观测影响最终输出或记录不完整时明确标为不可用/不合格；不把独立控制改称厂商内部。捕获CSV在该可选步骤之前保存，以保留先前证据。

## 资源与产物

一个服务器诊断进程会话上限900秒，含编译；外层纯标准库supervisor计时，不采集性能对比。到限只终止该会话自己创建的进程组，保存部分状态与日志。若无法确认终止，明确记录，绝不标为完成。缓存/临时文件和所有产物放在指定持久化数据目录中的唯一新目录。无自动重跑。

产物包括`diagnostic_report.md`、status、原输入位模式hash/stride、两次原样重放、两次clone捕获、当前IR/汇编及faithfulness检查、逐控制链原始tensor/误差/配置、32行`scores_head10_query14.csv`、可选dispatch记录、source/artifact manifest、环境/Git/资源/编译/运行日志。CSV的E/L是离线派生概率；原Kernel没有PV前归一化P，必须与独立控制的P区别标注。

归档包含本轮顶层代码、报告、原始tensor和编译文本；大缓存目录保留在服务器、不纳入归档。没有Benchmark、Profiler、185组重验、修Kernel、阈值改动、依赖变化、集成、push或merge。完成采集也只允许离线审查，不自动宣告根因确定或数值通过。资源/重放/插桩/环境问题立即PAUSE；达到上限或仍无法分离关键阶段，不追加诊断搜索。

## 本地证据边界

本地没有Torch/Triton/DCU。语法、AST等价、host参数、IR比较和supervisor控制流程可在CPU替身下检查；它们不证明目标编译、插桩忠实性或任何设备数值结果。目标结果以用户网页终端实际执行并回传的本次归档为准。
