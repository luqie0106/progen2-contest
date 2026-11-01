# 唯一下一项最小实验

**当前决定：NO-GO，停止当前候选扩大实验；无新的服务器任务。** 真实B1微计时五个区块均慢，历史有限GO已完成验证并被本结论覆盖。详见real_input_VH7Vr1_review.md。

最终决策 **NEED MORE EVIDENCE**，不是批准开始Triton Residual+LayerNorm实现。本轮已完成离线审查，以下仅为下一阶段方案，不执行DCU。

下一项仅做 **Block0 双Add边界的固定真实输入验证与微计时**：在确认的FP32集成身份下，从B1/P32/G256的首个decode步骤提取 transformer.h.0 的 Attention输出a、MLP输出m、原输入x，shape=[1,1,1536]。完整记录dtype、stride、storage_offset、对齐、别名和权重/源码SHA；参考为原独立执行的 `(a+m)+x`，不改Attention/QKV/MLP GEMM/LN。

下一阶段若获准实现，候选只输出y，用一个逐元素FP32 Kernel严格执行两次加法，保留中间FP32舍入，禁重结合，不做任何LN归约。禁止覆盖输入。非连续/偏移输入必须显式支持或回退。理由：独立Add已由Runtime→GPU关系证实，原临时t只有一个消费者，而LN归约顺序尚不清楚。

验收顺序：

1. 相同固定输入重复原参考，核查参考自身可重复；候选逐元素bit模式与参考完全一致。记录allclose、bitwise、ULP为独立字段；加入取消相消、大/小幅值、符号零、非有限边界样本检查。候选不得用FP64或改变舍入。
2. 先编译/预热，计时外同步并检查输出。分别报告设备事件时间及同步端到端微调用时间；ABBA重复，完整记录所有样本、进程环境和异常。核实2→1 Kernel及t不再物化，不能只看ATen数量。
3. 首个shape失败或收益落在噪声内则No-Go，不启动LN融合。通过才扩展B8 decode及B1/B8 prefill真实stride，再到四负载完整Token一致检查和未采集Profiler的ABBA计时。只在全部通过后考虑集成，不能自动merge。

这项最小实验不能直接给跨层LN融合盖章。跨层 Add+LN 的后续门槛是拿到目标build的原生归约语义，以及该边界真实形状、双消费者输出需求和精确时序；未满足前不开始编写其Kernel。独立LN不是首项，因为原实现已是单Kernel且数值风险高。

本轮没有产生任何候选GPU代码、服务器运行、模型/benchmark/测试逻辑修改。


## 后续阶段准备状态（2026-11-01）

以上为离线审查阶段的决定。用户随后明确授权进入实现与验证脚本准备阶段，已新增独立 `residual_add_experiment/`，含顺序双Add候选、真实输入采集器、固定输入回放与ABBA计时、编译/Trace证据保存和离线审查器。未改集成入口；未运行DCU；尚无目标编译、位一致或加速结论。服务器操作见 `residual_add_experiment/README.md`，本地工具检查见 `residual_add_experiment/LOCAL_CHECKS.md`。此准备工作不改变本审查的NEED MORE EVIDENCE结论。


## diagnostic.9THfbp后的决定

目标编译检查已通过，之前真实Block0首decode的1536元素逐位一致，但合成edge_0有118个NaN对位差异，16条保存实例只差符号位。当前候选NO-GO for timing，不再重复capture/replay。下一项最小诊断改为分别记录原生Add的中间t与最终y，覆盖NaN输入槽/符号/payload/quiet与signaling组合，以建立参考传播规则；尚未实现或运行。详见 diagnostic_9THfbp_review.md。全位模式门未放宽。


## 下一诊断工具已准备

用户继续授权后，新增nan-propagation工具，记录4096组NaN槽位/符号/payload/quiet-signaling组合的原生t、y及候选y；交换操作数仅作对照。原候选Kernel和验收门未变。11项CPU检查通过，目标DCU矩阵尚未运行。服务器步骤见residual_add_experiment/README.md的“原生Add NaN传播矩阵”。本阶段仍不计时、不自动修Kernel或集成。


## 4096组矩阵后的决定

原生右NaN优先与候选左NaN优先的两阶段经验模型在已测域均为0例外；1552个差异均为NaN对。当前候选继续NO-GO for timing。唯一后续实现方向是独立NaN传播修正版，逐次Add处理右输入NaN并保留原中间舍入，不硬编码payload；需重新检查带选择路径的数据依赖和开销。此修正版尚未实施。详见nan_propagation_hQ4K4b_review.md。


## nan-right已准备，目标验收待运行

按用户继续指令，新增保留两次FP32 Add并逐次选择右输入NaN位模式的隔离候选，供矩阵/edge诊断使用。CPU实际AST对回传4096组目标输出通过，13项本地检查通过。未在DCU编译或运行新候选，未进入微计时或集成；当前状态NEED MORE EVIDENCE。默认original失败对照仍保留，不能以此本地结果覆盖原NO-GO证据。服务器步骤见实验README的nan-right小节。


## nan-right目标矩阵通过后的决定

原包nan-right.ANvHcx矩阵4096组与3组edge零差异；原依赖门对单元素向量lane0转换误拒绝，已离线核验实际LLVM/机器码并重评通过。无需重跑同一矩阵。唯一下一数值实验应扩展未测NaN payload、随机位模式、异常幅值和偏移/对齐；通过后再进入真实输入及微计时。扩展工具尚未实现，当前NEED MORE EVIDENCE，不自动启用集成。


## 扩展数值工具已准备

按用户继续指令，准备extended模式：60组配置覆盖3个shape、4类位模式和5组offset，各3次观察，保存完整storage/outputs和每组编译产物。16项CPU工具检查通过，目标扩展未运行。当前Kernel不变，严格验收门不放宽，不进入计时；服务器步骤见实验README扩展小节。回传原包后先做CPU离线复核，再决定是否开始真实输入复核与微计时。


## 扩展验证已通过：下一阶段有限GO

extended.vI9djg共60组、1,259,520个元素三元组零差异，三次重复、input storage/canary、编译门及44源码/600文件哈希通过。GO仅限准备nan-right真实Block0固定输入复核及微计时，不是集成或完整Token验收。replay仍默认original，下一步须加入显式variant与身份记录，再在同提交下重新capture/replay。尚未运行真实候选回放或计时，详见extended_vI9djg_review.md。


## 真实回放与微计时工具已准备

按用户继续指令，replay新增显式nan-right及必需的60组扩展原包证据门。当前Kernel未改；19项CPU工具测试与完整原包/当前Kernel关联正例通过。需在新提交下重新capture Block0首decode，然后严格位一致、edge/编译检查通过才做5区块ABBA微计时，最后核实2→1 Kernel及输出/输入不变。完整服务器命令见实验README末节。目标真实回放及微计时尚未运行，整体仍NEED MORE EVIDENCE。
