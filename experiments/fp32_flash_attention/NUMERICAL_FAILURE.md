# FP32 FlashAttention：首轮算子数值验证未通过

日期：2026-11-01。结论：**NUMERICAL_FAILURE**。

当前原型不满足预先固定的算子误差标准，本轮停在正确性阶段。未执行性能测试，不提出模型集成建议。原型、协议、历史报告及服务器原始产物均保留。

## Confirmed

### 运行和来源

- 实验分支：`feat/fp32-flash-attention`，从干净的本地集成 HEAD `8a0d526b5f7ce49a30736d05c841aee093e30c01` 创建，无额外 worktree。
- 实际测试的独立源码提交：`ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a`。回传的4份原型/运行器/资源检查/数值协议文件与该提交逐字节相同。
- 服务器集成 HEAD：`11e27f85bf3e64202c0e3772bf19571eae762a28`。本轮代码由自包含命令保存到独立数据目录运行，没有切换服务器分支或修改集成入口；已有12个未跟踪路径被保留。
- 产物：`data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk/`；归档 SHA256：`43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6`。归档16个文件与已解压文件一致，源码 manifest 校验通过。
- 环境/布局和准确 scale 由此前两次实测确认，详见 `STAGE1_COMPLETE.md`。目标为 BW/gfx936、HIP6.1.25065、Torch2.4.1、Triton厂商3.0.0，FP32输入输出、H16/D96。当前运行重查资源和源码；日志、配置、原始 JSONL、失败张量、缓存均已保留。
- 被测试的 Prefill 使用显式IEEE FP32 QK/PV dot、FP32 Online Softmax/输出累加、D128内部padding和实测输入stride，没有外部输入复制或低精度转换。只证明已触达的 B1/L32 Prefill 路径完成了编译执行，不能扩展为全部 FP32 FlashAttention 可行性证明。

### 数值结果

185个预定测试中，9个通过，第10个失败，余下175个未运行。只触达 B1/H16/Q32/K32/D96 的两种mask路径；B4、B8、L512和全部Decode尚未进入测试。不能把前9个结果当作全算子通过。

失败配置：`B=1, H=16, Q=K=32, D=96, causal=False, fixture=large_logits, seed=20261101`。Q/K为确定性Gaussian乘8，V为带符号Gaussian；参考仍为目标设备上的FP32 Math SDPA，scale为`0.10206206890174671`。

| 项目 | 实测值 |
|---|---:|
| 最大绝对误差 | 7.742643356323242e-5 |
| 最大误差位置（B/H/Q/D，零起始） | [0,10,14,16] |
| 原型值 | -0.5325210690498352 |
| Math SDPA参考值 | -0.5325984954833984 |
| 此位置固定允许误差 | 7.662992477416992e-5 |
| 最大误差/允许值 | 1.0103942264253793 |
| RMS error | 2.3486981732473786e-6 |
| RMS界限 | 1.0e-5 |
| 最大相对误差（分母下限1e-3） | 0.012769372102240118 |
| 超出逐元素界限的元素 | 1 / 49,152 |

逐元素界限仍是 `5e-5 + 5e-5*abs(reference)`，RMS界限仍是 `1e-5*max(1,RMS(reference))`。相对误差最大位置为`[0,11,23,65]`，与最大绝对误差位置不同；原始 JSONL 和离线审查 JSON 保留对应信息。RMS通过不能覆盖逐元素失败，差距接近界限也不能据此放宽标准。

参考和两次原型输出均有限；原型两次执行逐bit相同；输入不变、shape/dtype/stride检查通过。失败张量保存于`failure_tensors.pt`。离线审查使用只允许FloatStorage、tensor metadata及OrderedDict的读取器，直接从保存的FP32字节复算误差，确认上述单元素超界和重复执行结果，不需要安装Torch。

原测试在首个失败后立即停止，`timing_run=false`。未采集任何微基准、端到端性能、Token一致性或ABBA结果，没有PROMISING/CORRECT_BUT_SLOW证据。

### 离线诊断的实测输入与独立模型

使用同一保存的FP32 Q/K/V，以Python FP64 `fsum/exp`构造两个诊断模型：①未缩放点积后乘准确scale；②先将Q/K分别乘`float32(sqrt(scale))`并舍入为FP32，再用FP64点积/Softmax/PV。二者都不替代原FP32 Math SDPA验收参考，也不模拟设备真实归约顺序或exp近似。

在超界坐标，模型①输出`-0.532570381656694`，模型②输出`-0.5325685487524505`。该行FP64主导概率约为0.529079和0.470921，对应分数约148.256900与148.140452，差约0.116448；其余概率很小。两个诊断模型该坐标相差约1.83e-6。这些是诊断计算，不能说明原型或参考已达到高精度oracle的数值要求。

## Inferred

错误集中在放大Q/K的fixture，其他已测普通Gaussian/零QK/近均匀fixture误差较小；目前证据与FP32舍入/累加顺序差异被接近的主导分数放大相容，未证明精确根因。不能完全排除D128 padding导致的归约顺序变化、exp近似和归一化/PV累加贡献。

官方PyTorch2.4.1的Math实现先分别缩放Q/K再matmul，当前独立原型则先dot再乘scale，两者数学等价而FP32舍入不同。服务器是厂商定制构建，尚无其native C++源码证明与上游相同，不能将这点单独认定为根因。[PyTorch v2.4.1 attention.cpp](https://github.com/pytorch/pytorch/blob/v2.4.1/aten/src/ATen/native/transformers/attention.cpp#L678-L726)

离线两个模型的差异不足以单独复现实际原型与Math SDPA的差距；真实FP32点积顺序、缩放舍入和exp/累加仍需分段设备证据才能分离。

## Unknown

- 服务器实际QK分数、Softmax概率、Online归一化和PV中间值，以及厂商Math SDPA精确计算顺序。
- 是否可在不放宽标准、不降低参考精度、不改测试fixture的前提下修正原型，并保持潜在性能优势。
- 未运行的175个算子测试、Decode编译/正确性及完整模型生成一致性。
- 所有相对Math SDPA的设备执行时间、完整调用净耗时和模型收益。

本轮保留该原型与冻结协议，停止扩展测试、参数搜索和性能阶段。若开启后续数值诊断，应先重放同一个失败样本，分别比较QK、缩放、Softmax和PV；任何修正仍须按原185组和原阈值从头重验，再决定是否允许计时。本报告不将未解决的问题扩大为“FP32 FlashAttention不可能”或“没有性能价值”的结论。

## 复核与保存

`review_numerical_failure.py <本次明确目录>` 可复核归档、源码身份、保存的误差值、超界元素及FP64诊断。`numerical_failure_review.json`保存本次复核结果。离线审查与Python3.10语法检查通过；未修改原型、数值协议、参考实现或历史测量。
