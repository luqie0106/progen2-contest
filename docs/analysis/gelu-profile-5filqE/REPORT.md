# Eager / custom-gelu 配对 Trace 复核：5filqE

## 操作与配置

仅离线读取用户提供归档，生成本目录脚本、JSON、CSV和报告；未改动模型、Profiler、Benchmark或任何分支。

归档 SHA-256：`5ca02e177849dde8818efd051ced6d4e1a1f4341bc9f459c28418af80a7d490d`。

两组同提交3559e68，FP32，Torch 2.4.1 / HIP 6.1.25065，设备BW；每组同进程B1→B8，8 token，module_scopes=false。四项completed且same=total。该窗口含prefill，不能当纯decode或完整Benchmark。

## Kernel 与激活路径

所有kernel/copy/memset均按类别读取，排除gpu_user_annotation。每条设备活动均有唯一correlation对应runtime，单一device/stream 0。Eager设备活动全部可通过runtime External id连接到唯一同线程包含runtime的CPU ATen；custom中216个_gelu无这种ATen父事件，保留为无ATen归属，但其runtime链接唯一。没有按kernel名称或时间猜原生模块归属。

|组|负载|kernel数|copy数|Profile墙钟 ms|忙碌并集 ms|设备空档 ms|
|---|---|---:|---:|---:|---:|---:|
|eager|B1|10218|603|440.804|83.080|357.299|
|eager|B8|10495|218|445.786|103.539|341.564|
|custom-gelu|B1|8706|603|427.843|77.895|349.566|
|custom-gelu|B8|8983|218|491.765|97.889|393.146|

忙碌并集=全部捕获kernel/copy/memset时间区间并集；设备包络=首活动开始至末活动结束；空档=包络-并集，排除首尾未捕获准备/等待。该数不是设备利用率或可回收预算。

Eager使用唯一runtime/ATen关联，逐项核对设备顺序mul→pow→mul→add→mul→tanh→add→mul，两个负载各216组；与已审查的gelu_new源码一致。这是源码辅助的功能识别，不冒充原生MLP父链。custom各216个_gelu（源码唯一自定义候选），每组减少216×7=1512个kernel，copy数保持不变。

|负载|Eager激活kernel累计 ms|custom激活kernel累计 ms|Eager激活序列内部空档 ms|
|---|---:|---:|---:|
|B1|5.001|0.558|18.870|
|B8|6.895|1.173|17.797|

融合后没有激活内部的相邻kernel间隔，但其前后边界仍存在。不能把Eager内部空档直接当端到端收益相加。

## 提交节奏与B8回退

连续设备空档按区间并集求补；每个空档的下一项工作用correlation找runtime。进一步对所有未来捕获活动的runtime进入时间取后缀最小值，检查空档开始时是否存在已进入runtime、但尚未执行的后续活动。只说明捕获数据中的提交顺序，不能排除漏采，也不等于硬件队列采样。

|组|负载|正空档数|空档median µs|p90 µs|p99 µs|无已进入runtime后续工作的空档 ms|
|---|---|---:|---:|---:|---:|---:|
|eager|B1|10088|28.960|66.080|206.782|349.893|
|eager|B8|9666|30.880|66.080|204.000|334.324|
|custom-gelu|B1|8915|33.760|67.040|203.680|342.577|
|custom-gelu|B8|8493|41.920|75.520|213.810|387.701|

Eager激活内部launch进入间隔中位数B1=17.640 µs，B8=17.740 µs；融合将这组8次提交变为1次。全局间隔分布因删除短激活序列而改变，不能仅用融合后全局median更高宣称每类主机操作都变慢。

B1：设备忙碌83.080→77.895 ms，空档357.299→349.566 ms，Profile墙钟440.804→427.843 ms。

B8：设备忙碌103.539→97.889 ms，空档341.564→393.146 ms，Profile墙钟445.786→491.765 ms。忙碌减少5.650 ms、空档增加51.581 ms。custom B8空档中387.701 ms（约98.6%）在空档开始时无未来捕获工作已进入runtime。最长单空档299.040 µs，因此不能把约46 ms回退归为一次同等量级长暂停。

custom B8最大空档的下一工作为HtoD，关联hipMemcpyWithStream；API在空档开始约283.286 µs后才进入。空档跨越若干RoPE相关形状/算术及转换ATen事件。该关联并不证明整个空档是copy开销，也不将无标记时间直接称为Python/dispatcher。精确值见analysis.json和gap CSV。

全模型addmm关联设备活动累计：B1 25.655→25.383 ms，B8 33.201→33.450 ms，包含copy及其他投影，不能当纯MLP GEMM关键路径。没有直接证据支持GEMM计算增加约46 ms的解释。

## 可以和不能得出的结论

已验证仅GELU融合减少kernel、激活设备执行及内部逐算子提交；全模型大量主机提交空档仍保留。本次B8 Profile回退主要表现为空档增加，而非设备忙碌增加。

尚未区分候选主机路径、Profiler扰动、CPU调度/频率及外部负载造成的影响；不能把本次单个Profile外推为无Profiler正式性能结论，也不以已有Benchmark正收益覆盖此次回退。没有测得精确DRAM字节、纯Python开销、allocator成本或原生模块关键路径。

建议保留现有候选与结果，先不改Linear或编译参数。若需要继续定位B8，下一轮优先同配置的CPU-only与CPU+DCU配对并记录进程状态，或显式启用现有无采集短窗口对照；这类实验须与正式Benchmark分开，不修改归属算法。避免仅反复跑同一Trace后挑选快轮次。

## 文件

analysis.json含逐负载数字、Trace hash、唯一关联计数及最大空档。四份*-gaps.csv含所有连续空档和下一runtime关联；analyze.py可离线复算。
