# B8 三指标补采复核：m7yCB2

## 结论

本轮正反序均未复现5filqE的custom B8空档+51.58 ms；匹配的无Profiler短窗口、CPU-only和CPU+DCU均观察到候选更快。新证据不支持将该单次异常认定为custom-gelu固有回退，也不能证明先前异常完全由Profiler单独造成。

## 完整性

归档SHA-256：`262a1c7ad3df28eade5446ce1992f3964312515e6d42fa21cc08afe5a3ec9cf3`。

8个进程、16个负载窗口均completed，同提交81ae2a6，Torch2.4.1/HIP6.1.25065、FP32，固定B1→B8、每负载8 token，无模块Hooks。每窗口无采集和采集输出均一致，合计32个生成窗口通过短窗口一致率。源码状态仅未跟踪checkpoints。每进程启动前保存的ps快照没有Python进程；不能排除其他用户、其他容器、非Python程序或采样后的负载变化。

## 1. Host Submission Delay

CPU+DCU Trace中所有设备活动均有唯一correlation到HIP runtime，单设备stream 0。空档为kernel/copy/memset忙碌区间并集的补集，排除设备annotation。对每段空档，检查所有未来捕获工作的最早API进入和最早API返回，切分为进入前、进入后首次返回前、返回后设备开始前三段；逐段和总量守恒检查通过。

|轮次|候选|Host进入前 ms|API执行中 ms|返回后等待代理 ms|总空档 ms|
|---|---|---:|---:|---:|---:|
|forward|eager|237.493|43.093|56.541|337.128|
|forward|custom-gelu|229.653|40.439|56.117|326.209|
|reverse|eager|231.771|42.452|58.544|332.767|
|reverse|custom-gelu|232.115|39.713|53.995|325.823|

正序Host进入前237.493→229.653 ms，减少7.840 ms；逆序231.771→232.115 ms，增加0.344 ms，未复现先前增加50.266 ms。

紧接每段空档下一设备活动关联API的进入时间差中位数（有符号，允许API先于空档开始）：正序18.072→21.811 µs、逆序17.352→22.354 µs。候选移除了大量短激活序列，样本构成变化；不能仅凭这个全局中位数变大就说总提交延迟恶化。

## 2. Submitted-but-waiting Gap

API返回后等待代理不是GPU实际收包或精确硬件队列时间；API进行中的部分单列，不能随意并入排队。CPU-only和无Profiler没有设备时间线，不能计算这项。

|轮次|候选|返回后代理 ms|占总空档 %|
|---|---|---:|---:|
|forward|eager|56.541|16.77|
|forward|custom-gelu|56.117|17.20|
|reverse|custom-gelu|53.995|16.57|
|reverse|eager|58.544|17.59|

候选返回后等待代理正序56.541→56.117 ms、逆序58.544→53.995 ms，均未增加。两轮kernel数均10495→8983，copy数218不变。

## 3. Profiler Overhead

每进程先同输入无Profiler生成，再进入所选采集模式；差值描述该次采集相关扰动，不是独立随机化的纯Profiler成本。无采集对照仅一次8 Token诊断，不应命名为完整Benchmark；已保存的无Profiler完整四负载Benchmark作为另一项性能证据，不从其中减去8 Token Profile。

|轮次|采集|候选|无Profiler ms|有Profiler ms|差值 ms|增幅 %|
|---|---|---|---:|---:|---:|---:|
|forward|cpu|eager|286.811|440.862|154.051|53.71|
|forward|cpu|custom-gelu|284.694|428.587|143.893|50.54|
|forward|cpu+cuda|eager|286.651|441.682|155.031|54.08|
|forward|cpu+cuda|custom-gelu|281.550|425.271|143.721|51.05|
|reverse|cpu+cuda|custom-gelu|277.792|424.697|146.905|52.88|
|reverse|cpu+cuda|eager|285.796|437.688|151.892|53.15|
|reverse|cpu|eager|288.905|443.817|154.912|53.62|
|reverse|cpu|custom-gelu|278.421|421.981|143.560|51.56|

CPU-only本身已带来约144–155 ms的B8生成计时增加，CPU+DCU约144–155 ms，范围接近。支持主机事件采集本身有明显扰动；不同进程状态不能完全控制，不能将两类相减当精确设备侧采集成本。停止采集、key averages聚合、Trace导出成本独立保存在analysis.json的postprocessing_s，不加入上表生成计时。

同方向、同采集模式所对应的无Profiler B8耗时，候选四次均比Eager低（约0.74%–3.63%）。这些是匹配短窗口观测，不替代完整Benchmark，也不构成四个完全独立的设备状态重复。

## 边界与后续

51.58 ms异常没有在本轮复现；不能删除该旧轮次，也不为它编造唯一根因。无Profiler模式没有设备时间线，不能直接证明其中存在或不存在同等设备空档；只能观察是否有对应的墙钟回退。本轮未观察到相应回退。

目前足以停止把B8一次Profile变慢当作固定候选缺陷；保留custom-gelu的精度通过和两轮完整Benchmark正向证据。本次仅归档离线证据，不开展组合分支或新优化；不因异常未复现就调整容差、关闭验证或修改原Profiler归属。

归档内容为本报告、analysis.json、timing_comparison.csv和离线复算脚本analyze.py。逐空档CSV可从原始归档复算，未纳入Git。未修改实验实现或服务器文件，未创建组合分支。


## 离线复现

```bash
python docs/analysis/gelu-overhead-m7yCB2/analyze.py /本地归档/gelu-overhead-pair.m7yCB2.tar.gz --output /本轮派生结果目录
```

重新读取全部8份metadata及8份CPU+DCU Trace的输出与保存analysis.json完全一致；三段空档守恒检查通过。CPU-only Trace不用于设备空档分析。
