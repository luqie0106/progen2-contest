# Block-local MLP dispatch：正式24场景Gate2审查

**GATE2_FAILURE，暂停晋级完整模型ABBA。** 真实DCU运行与离线复核均完整结束，23/24案例通过、47/48计时scope通过；唯一失败为load3、第13层、M128 prefill的隔离MLP均值回退1.020128%，超过预设1%上限。不能改用另一scope、删掉该案例或放宽门槛宣布通过。

## 身份、数值和证据完整性

- 分支 `feat/mlp-block-dispatch`，运行HEAD `6e6409484e2cb3dd59fe0620b279f7d8325bd47c`；计算候选仍冻结于 `3c7075a5b47bc36589a976184143451ef9bb2f6c`，无新solution或算术修改。
- 原包 `data/20261101-181601.raw-results.tar.gz`，SHA256 **`6c3c424360feed8da47dc46bd6710ef148fcfa6cd59ef290cbbb1591476dc84b`**。约121MiB，原样保留在data；没有把大tensor归档提交进Git。
- 204项源码哈希与运行提交Git blob一致；48个证据文件哈希通过；运行前后identity完全一致。已知根目录数据归档保留，不掩盖源码改动。
- 原只读检查器在本机复算GATE2_FAILURE，与服务端offline-review.json逐项相同。24个真实案例、48个scope、1536条计时leg覆盖完整，没有截断或选择最快样本。
- Python3.10.16、Torch2.4.1、HIP6.1.25065、BW/gfx936；FP32、TF32=false、matmul=highest；TunableOp enabled/tuning=false。实际模型/config/资产与完整Token验收相符。
- 已保存的TOKEN_PASS前置证据重新复核通过；这是此前完整生成结果，本轮仅重新捕获控制模型两步输入，没有重复进行完整模型Token验收。
- 本轮384/384局部tensor tolerance/finite比较通过，最大绝对差3.0517578125e-05；192项逐bit相等。不把局部容差通过解释为logits逐bit相同。
- 27层候选安装、共享参数/激活/dropout核查通过；全部48条案例/侧别入口记录符合A原ATen、C prefill原ATen、C decode实际native方法入口。观察器在计时前移除。

## 各类门槛结果

|Scope / 阶段|通过数|本轮结果|
|---|---:|---|
|完整block / decode|12/12|相对A改善2.853%～3.263%，均满足原stable_positive|
|完整block / prefill|12/12|最大均值回退0.194%，满足不超过1%|
|预绑定MLP / decode|12/12|相对A改善21.656%～23.008%，均满足原stable_positive|
|预绑定MLP / prefill|11/12|M128第13层回退1.020128%，失败|

完整block的decode（单位us，A/C时间为三个代表层的均值；改善范围是逐层比值）：

|负载|M|A均值us|C均值us|逐层改善|
|---|---:|---:|---:|---:|
|B1/P32/G256|1|750.645|726.398|3.207%～3.263%|
|B8/P32/G256|8|746.542|724.417|2.853%～3.026%|
|B4/P32/G512|4|751.860|729.317|2.921%～3.039%|
|B4/P512/G64|4|752.907|730.081|2.937%～3.119%|

这些是局部block的调用墙钟，不是generate加速比，也不是裸GEMM/kernel时间。保留本轮正向decode证据，但它不能覆盖事先要求的prefill失败项。

## 唯一失败项

`load3_b4_l32_g512:13:prefill`，M128，scope=`mlp_bound`。统计中的B即候选C，不是额外方案。

|指标|数值|
|---|---:|
|A均值|331.999914 us|
|C均值|335.386738 us|
|均值回退|1.020128%|
|允许的C均值上限（A×1.01）|335.319913 us|
|超出上限|0.066825 us，约0.020128个百分点|
|节省量95%配对block-bootstrap CI|[-7.324109, +0.572252] us|
|A / C样本CV|1.623% / 1.584%|
|原8-MAD离群标记|两侧均无|

节省CI跨零说明本轮不足以证明稳定的负收益；但本项预声明的接受条件是均值回退不超过1%，不是“CI含零就通过”，故判失败。超限幅度小也不构成修改规则的理由。

同案例的完整block：A847.478527us、C849.120539us，回退0.193753%，符合该scope的1%上限；其节省CI为[-2.845348,-0.587461]us。不能把完整block通过替换掉隔离MLP失败。

## 技术解释和后续边界

源代码确认，prefill的`mlp_bound`两侧都调用原MLP forward，且fc_in/fc_out、参数、act/dropout共享；此scope不执行候选block的阶段选择，也不调用native。故不能将这项回退归因为native GEMM或新阶段判断执行成本。

同路径不保证每次墙钟相同。不同Module实例的调用、主机供给、设备状态、缓存和其他运行时因素的贡献在本轮没有被分别测量；不能仅凭CV或CI跨零认定是“纯噪声”，也不能据此宣布生产prefill确实存在1.02%固定回退。相邻层的同scope改善分别为+0.419%和+1.019%，只是本轮描述，不足以定位硬件根因。

建议保留当前候选和decode正向证据，先审视同路径对照的测量稳定性。若另外决定复测，应事先冻结独立整轮24案例、同一统计与门槛，并同时保留本轮失败；不能只重跑失败项直到通过。本轮不自动复测，不改实现或门槛，不启动完整模型ABBA、Benchmark、Profiler或合并integration/main。

## 原始证据与派生文件

完整包中的 `block-inputs.pt` 保存本轮真实输入与past，`raw.jsonl`保留全部1536条leg，日志为目录旁的`20261101-181601.log`。原案例输出、模型/环境身份、前后源码、原统计、路由与Token前置证据均保留。

本Git目录的 `raw/` 是逐字节保存的顶层JSON/JSONL及完整日志/服务端复核子集，**不包含**大`block-inputs.pt`、重复Token前置目录及正式cases原文件；cases已在固定Token包和仓库中保留。raw内原manifest不改写，其指向完整包，不能对该不完整子集声称完整manifest通过。完整复算请解开data中的原包并使用原精确session目录。

派生 `cases.csv`列出全部48项结果，`audit.json`记录独立核对范围，`recomputed-report.json`为本地原检查器的复算结论。此次归档不修改原始数据或验收实现。
