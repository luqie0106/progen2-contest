# ProGen2 MLP native FP32 GEMM experiment

## 1. Executive conclusion

**ENVIRONMENT_BLOCKED** — 本地是 macOS/CPU Torch 2.4.1，没有 HIP/DCU；已完成独立实验实现和CPU检查，原生扩展编译、候选可运行性及性能均等待服务器实测。不宣称默认GEMM已最优，不宣称发现收益。

## 2. Runtime identity

- 独立分支：`exp/mlp-fp32-gemm-native`，从远端最新 `integration/fp32-optimized@8a0d526b5f7ce49a30736d05c841aee093e30c01` 创建。
- 未修改main、integration及已有模型、Attention/RoPE/QKV/KV/GELU、Benchmark文件；不merge，不使用额外worktree。
- 实验运行的commit、完整git status、源码SHA256和前后身份由新session的manifest保存。每轮自动输出独立完整包。
- 不猜测本轮服务器环境。environment.json保存Python/Torch/HIP、设备/arch、DTK路径及可读取版本文件、BLAS偏好、Tunable状态、库路径与symbol；模型资产和实际模型源SHA另存。

## 3. Real MLP GEMM semantics

源码 `ProGenMLP.forward` 为 `fc_in → act → fc_out → dropout`，集成只把act换成现有custom GELU。fc_in/out均有bias，输出立即消费。模型实际权重和运行tensor仍需本轮采集确认。

| 项目 | fc_in | fc_out |
|---|---|---|
| 源码/config预期 K→N |1536→6144|6144→1536|
| 预期权重shape、stride |[6144,1536], [1536,1]|[1536,6144], [6144,1]|
| 逻辑语义 |X_flat @ W.T + bias|X_flat @ W.T + bias|
| 原生列主序 |T/N，m=N,n=M,k=K|同左|
| lda/ldb/ldc |K/K/N|K/K/N|
| alpha/beta |1/1，先把bias广播写入C|同左|

M是所有输入前导维度的乘积。预期decode为1/4/8；四个prefill分别32/256/128/2048。两阶段分开，不平均掩盖。

采集全部27层、四负载的prefill及第一个decode；保存第0/13/26层真实输入和两投影权重/bias，M4两个上下文均保留。所有shape、dtype、stride、storage_offset、contiguous、device、layout写入semantics.json，真实tensor保存real-calls.pt。CPU副本保持原stride，storage_offset重建与原值分开记录。非连续真实输入显式停止，不暗中copy。

范围：这些是三个层、每负载两个步骤的真实样本，不是所有历史长度/Token的数值覆盖；完整模型验证仍单独进行。

## 4. Candidate inventory

第一轮只执行rocBLAS native SGEMM与实际问题`rocblas_gemm_ex_get_solutions`枚举的FP32 solution。8880明确排除；不固定替换成另一个未经筛选编号。不假设标准ROCm接口可用。

- 先读取当前工具链header，确认query完整签名，编译器检查普通rocBLAS接口。LP64静态断言；动态query从实际链接的库取得symbol。
- 每问题所有枚举候选均检查实际可执行性/数值；不支持的status记为拒绝。其他设备异常直接停止。
- C++持久handle、host标量、default math（禁用XF32路径）、FP32输入/输出/compute type。构造/枚举在计时外；forward只查预先固定M路由，不搜索、不创建handle/descriptor，不切Tunable开关。
- Python `nn.Module`到C++仍有桥接成本，并非“零包装”。Gate1/2使用与模型接入相同包装，成本包含在净计时内。
- hipBLAS/hipBLASLt只盘点实际库和symbols；TunableOp只读取binding/状态，不做运行时调优。未测试不等于不可用。结论只能限定已筛的rocBLAS后端。
- 原生扩展在计时外编译；Torch hipify文件写入缓存，不生成到仓库源码目录。依赖缺失/接口不兼容直接报错，无重试/降级/自动安装。

## 5. Operator benchmark

每个(role,M)先在三个真实层输入上对照当前PyTorch Linear；M4覆盖两个真实上下文。初始正确性在候选warmup/计时之前；reference重复性和候选重复性另存。

通过后每候选5次warmup、4个ABBA pilot block，每leg8次。按全量mean比排名且mean/median均获益，最多2个候选进入独立8个ABBA confirmation block，每leg16次。没有只挑min。

每leg保存包含最终同步的wall-clock和host enqueue（可能含等待）；setup、输出分配、bias广播、真实layout处理全部计入。固定原始输入/权重驻留设备，无计时内H2D/D2H、cast或contiguous副本。重复微基准可能使权重更热，不能直接推模型收益。

统计包含mean/median/min/max/p50/p90/stdev/CV。8-MAD离群标记预先固定，原样保留全部原始值；未过滤与过滤后均值/中位数均需获益，至少75% block获胜、前后半均获益且配对bootstrap下界为正。该bootstrap只反映同进程block，不是硬件受控跨会话置信度。

## 6. Numerical comparison

FP32-only，记录逐bit（含signed zero位模式）、max abs/relative error、finite、NaN/Inf、allclose。相对误差分母下限1e-12；算子allclose为`rtol=1e-4, atol=1e-5`，仅本轮候选筛选，未改变原官方/Benchmark验收。

不同累加次序允许末位差异，但选中候选仍需完整生成Token全一致。NaN/Inf或allclose失败的候选不计时、不晋级；不因为更接近某个高精度参考而更换默认对照。

## 7. MLP-level benchmark

Gate1没有确认赢家就停止。最多两组候选组合；没有赢家的M显式预选原ATen，路由不动态搜索。原custom GELU、dropout和其他模型逻辑保持。

每组在三个真实层、四负载prefill/decode共24个输入上比较A默认MLP/B候选MLP。每case8个ABBA block，每leg16次。任何改动M必须在所有保存上下文/层稳定获益；未改M也承担真实包装路径检查，均值回退超过1%即拒绝整组。

另存fc_in/GELU/fc_out独立测量、同桥接但走默认ATen的包装对照，以及单独插桩的native validation/stream/allocation/bias主机提交与BLAS提交时间。插桩不进入正式forward/Benchmark；这些host区间可能含等待，不能当设备Kernel时间，也不能与MLP墙钟或各分量相加。

只有完整MLP净收益通过才生成source/evidence hash绑定的gate2计划。任意改动M失败则该方案不进入模型。分支不因局部算子收益合并。

## 8. Model-level benchmark

NOT_RUN（本地无DCU）。通过Gate2后自动先运行A/B四负载完整生成数值gate，再执行独立进程A1/B1/B2/A2。每负载warmup3、repeat5；调用原benchmark_inference.py，没有改计时区间或一致率。

每次输出在原计时结束后保存；最早差异记录load/iteration/sample/generation_step/actual/expected（零基）。任意Token差异立即停止，不扩展数值归因。保存原result.json、stdout/stderr、outputs.json和runtime.json。

模型晋级保守要求全部负载在两个进程配对均改善，且总节省超过本轮默认进程漂移。不是强统计显著性证明；若MLP通过但只运行screen阶段，报告明确完整模型未测，不能把OPERATOR_GAIN_ONLY误读成MLP失败。

## 9. Interpretation

目前没有实际可运行候选/计时数据，不能说明哪些M获益、setup是否抵消、decode/prefill是否一致。全部结论待同一实际session原始文件复算。非连续layout、缺失API、编译错误和设备错误应按原错误处理，不静默降级到别的实现。

本地11项检查全部通过，覆盖统计门槛、异常/不完整数据拒绝、source/hash防串用、数值指标、包装不修改原模块与报告分类；Python语法和Torch 2.4 hipify源码转换检查通过。这些不构成HIP编译、真实模型或DCU验证。

实际完整入口本地预检：`7bc56eb1e5682ee80ead91662936b8bda76bd9d5`，`data/mlp-native-local/session-ayul62dw`，工作区前后干净，原生编译前在environment阶段退出1（No real HIP/DCU runtime），离线归类ENVIRONMENT_BLOCKED。原manifest、environment、state、stdout/stderr和review保存在local-preflight/；没有候选/性能测量。

## 10. Next action

**调查另一个原生 GEMM backend**是ENVIRONMENT_BLOCKED类别允许的后续选项；当前具体动作先在原DCU环境执行本轮rocBLAS探针，依据原始日志判断是否确有环境/API阻塞。尚无证据要求更换后端，不自动merge。

服务器完整步骤见RUNBOOK.md。所有报告生成程序随分支保存，使用本轮精确SESSION路径复核。
