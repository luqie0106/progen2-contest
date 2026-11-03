# MLP FP32 实验归档与正式验证

仅归档当前 MLP 单因素证据，不建立 RoPE/SDPA 组合分支，不修改模型或计时器。

## 已完成的证据

|来源归档|用途|复核文档|
|---|---|---|
|mlp-paired-profile.td9gKR.tar.gz|original / compile-mlp，B1→B8|本地初次分析；该轮不是最终custom候选|
|mlp-fp32-comparison.tar.gz|四候选开发Benchmark，custom两轮；20进程400次测量|[完整四负载复核](BENCHMARK_REVIEW.md)|
|gelu-paired-profile.5filqE.tar.gz|Eager/custom Trace及单次B8异常|[原始配对](../gelu-profile-5filqE/REPORT.md)、[三段空档分解](../gelu-gap-partition-5filqE/REPORT.md)|
|gelu-overhead-pair.m7yCB2.tar.gz|CPU-only、CPU+DCU、匹配无采集短窗口，正反序8进程|[采集扰动复核](../gelu-overhead-m7yCB2/REPORT.md)|

原始归档保留本地“运行结果”目录；Git保存报告、精简派生数据和复算脚本，
不加入大型Trace、编译缓存或公共模型权重。archive_manifest.json记录归档大小与SHA-256。
原始数据仍应另行备份，Git中的hash不能替代原件。

## 当前判断

- FP32 custom-gelu完整生成检查通过；两轮开发Benchmark全部配对方向正向，
  但进程状态变化明显，不能把单次最大收益当稳定成绩。
- Compile GELU/MLP在当前配置下回退，保留为对照，不据此调整编译参数。
- 先前B8多出51.58 ms空档主要位于HIP API进入前，CPU/设备补采未复现；
  不删除旧异常，不宣称唯一根因。
- 无采集8 Token诊断和完整四负载Benchmark是不同口径；都不能代替正式记录。

## 已完成：正式四负载入口

详见 [正式运行步骤](FORMAL_BENCHMARK.md)。
使用现有run_recorded_test.sh → run_public_test.sh → public_test.py，
每负载1次预热/1次测量，不运行Profiler，不改public_test.py。
按A1→B1→B2→A2保存四个完整进程，每进程均覆盖全部四负载。
重复运行用于检查稳定性，不把各轮各负载最好值拼接成正式成绩。
正式入口的四组JSON、完整日志及环境检查已回传并核对，见[正式验收归档](../mlp-formal-y2IZff/REPORT.md)。四组同提交084dc76，16项正式计时全部一致；每负载两次配对均有耗时下降（0.71%–3.17%），幅度仍受运行状态影响。

通过标准为本轮FP32生成全部一致、无异常、各轮同代码和同规格环境。
稳定收益按各完整进程分别比较，结合已有Eager自对照波动判断；不设武断固定阈值。
当前不执行组合实验，只有完成正式验证后才讨论下一阶段。
