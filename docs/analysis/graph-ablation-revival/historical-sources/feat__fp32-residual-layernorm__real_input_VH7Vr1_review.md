# real-input.VH7Vr1：真实输入与微计时最终判断

**NO-GO：当前nan-right调用路径不进入集成或更大规模实验。** 数值与资源消除已确认，但在选定真实B1 decode输入上局部调用显著变慢，符合此前“最小实验不快则停止”的条件。这里不宣称所有可能包装或所有shape都不可行。

## 身份与独立复核

原包：artifacts/real-input.VH7Vr1.tar.gz；SHA256 `4eab824bb2e6852a2cc90bd68a9551dfd494cb57156f416fb406ed3e74a91bf1`。
采集及回放均为 `5da0b5ee94f28a44184132211b89d1157df4ead4`，variant=nan-right。两阶段各45项源码哈希与记录提交一致；同源码、Torch/HIP/Triton/device/build及capture身份检查通过。既有60组扩展原包完整复核，并核实当前Kernel与其测试源码相同。

CPU离线重新核验capture.pt、output_bits.pt、真实输出与live y的int32位模式、编译产物、两份Trace及全部ABBA样本；核心B/A比值与服务器摘要相符。原始结果/status不改写。stdev在不同Python版本重算可能有极小末位差异，不当作性能变化。

## 数值与作用域

输入为Block0首decode真实a/m/x，shape=[1,1,1536]。live anchor、候选、参考重复、3组edge、计时后候选和原生参考以及输入不变检查全部通过。目标编译门通过。

正常采集只执行原模型2个贪心生成步骤并核对公开参考，候选未安装进模型；因此没有“候选完整G256生成Token通过”的成绩。此前4096矩阵和60组扩展数值证据仍有效，但不能覆盖未测完整模型。

## 5区块ABBA结果

每阶段100次；每路径预热20次。同进程固定真实输入，A是原生两次Add，B是nan-right包装调用，均计入自身分配和提交成本。

|区块|A同步host均值 us|B同步host均值 us|host B/A|event B/A|
|---|---:|---:|---:|---:|
|0|37.727645|89.957850|2.384401|4.211455|
|1|37.703645|88.156005|2.338130|4.199755|
|2|37.743160|88.026080|2.332239|4.217587|
|3|37.251205|87.143500|2.339347|4.160245|
|4|37.154035|87.064645|2.343343|4.187382|

全区块均值：同步host **37.515938 → 88.069616 us**；queued stream-event **14.362073 → 60.253260 us**。区块B/A中位数分别 **2.339347、4.199755**。五个区块两个口径均更慢，没有依靠最快样本或剔除慢区块得出结论。

host包含每次调用与同步；event是排队跨度，可包含host供给气泡，不是纯GPU运算。两者不能相加，不是两个可独立累计的成本。这里只有一个进程中的5个区块，不能作为5个独立服务器重复，更不能据此计算全模型加速。

## 单次计时后Profiler：优化边界真实，但不等于调用更快

|项目|原生A|候选B|
|---|---:|---:|
|实际Kernel数|2|1|
|该次GPU Kernel累计 us|7.20|2.08|
|正分配事件数|2|1|
|正分配总字节|12288|6144|

A的两个6144字节临时分配分别有释放事件，B仅一个6144字节分配及释放。结合源码，双Add临时Tensor确实被消除。两次采样的Total Reserved均为2097152字节，不能称GPU预留内存下降；allocator事件也不是HBM读写测量。逻辑t读写减少仍不等于实测HBM流量下降。

GPU累计是计时后每路径仅一次带Profiler调用，与ABBA的未采集host/event指标不同。不能把7.20→2.08直接称为稳定3.46倍Kernel加速，也不能拿5.12 us之差抵扣host差异或外推每Token收益。

当前结果与host供给/包装/调度开销占主导相符，但没有分别计量Python验证、Tensor分配、设备上下文、Triton缓存dispatch和HIP提交各自成本，具体归因 **Unknown**。不把NaN选择指令本身当作已证实的慢因。

## 决定与收尾

停止当前候选的B8/prefill/四负载完整Token或端到端实验；不合并、不改集成入口，不为已有负收益强行扩大实验。当前双Add融合的数学边界和局部严格数值可行，但现有可调用实现缺乏性能收益，因此本路线当前版本NO-GO。

若未来明确另开host开销优化研究，先做包装/提交归因与对等调用路径设计，再决定是否有必要重启GPU实验；这是未来独立方案，本轮未实施。不能删除输入检查后仅展示有利微数，或把GPU Kernel减少当作全链路加速。

本任务当前无待执行的服务器命令。原original候选NaN失败、nan-right局部数值通过以及当前调用性能失败均分别保留，避免历史证据混用。

## 复核工具

`python residual_add_experiment/audit_real_archive.py --archive reports/fp32-residual-layernorm/artifacts/real-input.VH7Vr1.tar.gz --extended-evidence reports/fp32-residual-layernorm/artifacts/extended.vI9djg.tar.gz --out <新审查目录>`

仅CPU离线运行，生成独立review.json及安全展开的原始证据；使用新输出目录，不覆盖原包。摘要real_input_VH7Vr1_analysis.json保留全部区块、memory事件和单次Kernel信息。
