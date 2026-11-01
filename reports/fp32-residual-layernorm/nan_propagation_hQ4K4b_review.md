# nan-propagation.hQ4K4b：完整矩阵审查

结论：**NO-GO（当前候选计时）**。NaN传播差异已在选定输入域内定位，但当前候选仍不满足严格位模式标准；本次没有修Kernel或放宽验收。

## 原包与运行身份

- 原包：artifacts/nan-propagation.hQ4K4b.tar.gz。
- SHA256：`3177ab31d49bb6848857567761084b8e6e4f6984371faec3b37eb16f56d66ac0`。
- 运行提交：`0b57f5c85417a69683a8de371569630936f7a605`。
- 41项源码哈希与运行提交Git blob相符；6项编译产物哈希、matrix.json哈希、Identity Trace哈希通过。
- 4096个case按原16^3笛卡尔积顺序完整覆盖，无缺失/重复；三个batch有效case=1536/1536/1024，末批padding不纳入统计。
- 6条观察路径均做3次观察，重复结果全部位模式一致；输入未变。status=completed不等于候选验收通过。
- 编译门全部通过；本次HSACO哈希与URElbB相同。Identity Trace有两条原生CUDAFunctor_add<float> Kernel和一条_double_add，确认被观察实现；不据此推导性能或原生ISA。

## 结果

|项目|case数|
|---|---:|
|总case|4096|
|候选与原参考逐位一致|2544|
|候选与原参考不同|1552|
|仅NaN符号不同|512|
|NaN payload不同（可同时含符号差异）|1040|
|全有限输入case|216|
|全有限输入case中的差异|0|

1552个不同输出全部为NaN对，没有非NaN输出差异。16种测试值含Inf/NaN，有限域样本只有216，不能用这个数量证明一般有限输入全部通过；也未覆盖完整FP32有限值范围。

## 传播规律：已测域内的经验模型

对每次原生Add，若右输入为NaN，输出匹配它quiet后的位模式；否则若左输入为NaN，输出匹配左输入quiet后的位模式。

|原生观察|至少一个输入NaN的case|上述规则例外|
|---|---:|---:|
|t=a+m|3072|0|
|y=t+x|3600|0|
|交换第一次输入的t=m+a|3072|0|
|交换最后输入的y=x+t|3600|0|

quiet指保留输入符号和payload并设置FP32 quiet位0x00400000。这里记录的是输出位模式映射，不能据此证明原生Kernel源码实现就是某种if/select，也不能证明未覆盖shape、dtype、build、地址对齐下相同。

候选在同一矩阵中与“每次Add在左输入NaN时优先选择其quiet位模式，否则选择右输入NaN”的两阶段经验模型完全一致（0例外）。当a/m为正负Inf导致t新生NaN时，也必须先使用该t再分析第二次Add；直接按a/m/x中的第一个NaN预测，会漏掉16个case，故不能用全局三输入优先规则替代分阶段计算。

此前的NaN符号差异不是随机抖动，当前矩阵也显示payload差异，不能仅修符号位。单独交换原生第一次输入或最后一次输入相对原参考仍分别有384/1168个输出不同。交换对照并非候选修复方案；Triton源代码交换操作数也不能保证目标编译保持所需指令操作数位置。

## 推荐的唯一后续实现边界

如继续实现，应创建隔离的NaN传播修正版候选：保持两次FP32 Add及中间舍入，分别按右输入m和x的NaN状态选择其quiet后的位模式；不硬编码任何已测payload。保留当前候选作为失败对照，不直接改参考、集成或删除失败样例。

需要确认普通路径、Inf相消产生的新NaN、signed zero及subnormal行为均未改变。新候选可能引入整数检测/select，必须重新检查目标ISA、依赖和访存；不能假设这部分开销可忽略。现有“直接两条fadd依赖”门不自动适用于插入选择的版本，后续需验证选择前后的真实数据依赖，不能简单关闭原编译门。

最小验证顺序：先同4096矩阵与原三组edge严格逐位，再扩展未测payload及其他有限随机位模式；全部通过后重新做真实Block0固定输入验收和微计时。此报告只提出方案，没有实施新Kernel或运行新实验。若收益不值得整数处理成本，应停止，而不是为逐位样例无限堆补丁。

## 离线复算

`python residual_add_experiment/analyze_nan_probe.py --archive reports/fp32-residual-layernorm/artifacts/nan-propagation.hQ4K4b.tar.gz --out <新summary.json>`

只用标准库，核对原包内容、源码/产物/矩阵/Trace哈希、case覆盖和重复性，并从原始行重算规则例外与差异分类。已有摘要nan_propagation_hQ4K4b_analysis.json不回写原始记录。目标权重不在本次synthetic包中，本次没有模型/Token结果或性能成绩。
