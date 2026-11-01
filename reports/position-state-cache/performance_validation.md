# 性能验证与证据边界

> 后续服务器证据：`session-83f1hg7s`的A/B完整四负载各4608/4608，micro已完成；A1在预热前停止，尚无端到端成绩。以下首次交付状态保留作历史记录，最新结论与修复见[服务器故障复核](server_session_review.md)。

## 本轮结果

**NEED_MORE_EVIDENCE**。微基准、实际Host/Device开销变化及完整四负载Benchmark均未执行；本地没有DCU，完整生成数值门禁尚未满足。因此不标记MICROBENCH_GAIN_ONLY、NO_PERFORMANCE_GAIN或ACCEPT。

| 指标 | 本轮证据 |
|---|---|
| 命中避免arange构造 | Confirmed：源码与CPU命中期间arange抛错测试 |
| DCU Kernel Launch实际减少 | Unknown：当前候选未采集 |
| CPU时间 / GPU时间 / Copy / 同步变化 | Unknown：未测量 |
| 单操作加速 | Unknown：微基准未执行 |
| 四负载逐次时间、均值及变化 | Unknown：Benchmark未执行 |
| 收益超过噪声、两轮方向一致 | Unknown：没有本轮硬件数据 |
| 扩容实测成本 | Unknown：只验证正确性，没有计时 |

**Confirmed（历史，不是本次A/B）：** 审查报告固定`4327624`中offline_audit.json复核的集成N1运行于`11e27f8`、Torch2.4.1/HIP6.1.25065/device BW；B1/B8 G8分别有8条arange launch，累计设备Duration 17.76/17.44µs。原始包为`reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz`，哈希`ead39ce86e9b8acbf73b5c4dcc14a33160484e6ad91d8e443084e07af0eb0f75`。这说明原路径确实发过kernel，不能预测本候选端到端收益。

历史含prefill的8步采集约把生成+同步耗时放大至2倍；arange设备Duration、主机API墙钟和设备idle不能相加为收益。**Contradicted：** 依据少几个kernel即可声称完整推理优化成功。

## 已准备的测量流程（未运行）

### Position微基准

`tools/bench_position_state.py`需同一源码的完整数值gate，且要求真实HIP；不以CPU时间替代DCU。

- 位置范围覆盖P32/P512、decode offset32/512。
- 三种模式：原arange+unsqueeze/view；完整预分配表hit；小容量4增长到所需范围。每种50次独立样本。
- 记录每次host enqueue、完成等待墙钟、CPU process time及GPU event span；同步只在测量边界，不加入runtime get。
- grow的初始小表构造在每次计时前，实际增长arange在计时内。生产默认已预分配完整limit，grow是诊断项，不混入命中时间。
- 单独Profiler CSV记录算子调用、CPU/设备Self、CPU/设备内存字段，复用原count_launch_apis白名单计主机launch API；没有把API数当真实设备kernel数。
- live allocator delta与保留表大小单列；delta不等于分配次数或总分配字节。嵌套Profiler内存字段不能跨算子直接相加。
- GPU event span可能包括host供给间隙，尤其hit不发数据kernel时，不把它称纯GPU计算时长。小操作完成时间可能被测量同步本身主导，必须保留raw samples。

### 完整Benchmark

`tools/run_position_state.py`在全负载数值通过后，顺序执行A1→B1→B2→A2，每进程每负载warmup3/repeat5；A=`qkv_fp32_optimized`，B=`position_state_cache`。均在同一源码checkout；初始化分别在计时外；复用原`tools/benchmark_inference.py`，未改其计时或一致率逻辑。

生成/返回字符串及结束同步保持原计时范围。外层worker仅在计时外保存实际安装身份、输出、日志与命令，第一处差异就停；每侧每负载10次、总体80次测量全部保留。summary.json逐负载包含每次time_s/same/total、A/B mean、相对变化、两组反序进程差值与各侧进程漂移，不挑最快值。

每轮唯一session目录，保存manifest、全部tracked Python源码及输入哈希、模型资产哈希、实际Git身份、Torch/HIP/device和相关运行配置；每阶段ps快照仅作线索，不能证明整个运行无外部竞争。**用户须确认服务器没有其他正式测试后启动。**

默认不做整模型Profiler；微基准自身的单操作Profiler采集如上所述。可选`--profile`在性能后以原工具采集A/B各B1/B8的8 Token CPU+DCU窗口并跑原accounting；不改采集/归属框架，完整Trace仅`--trace`显式启用。partial覆盖率和已知Duration照原规则，accounting pass不等于完整归属。

## 结果判定

先分别回答位置自身、host/device/launch/分配、端到端及噪声六项，不以其中一项代替其余项。位置hit可能节约一个launch，却新增Python get、slice/view开销；**Inferred**：收益可能较小或被噪声覆盖。

若局部微基准更快但端到端不稳定，只能标`MICROBENCH_GAIN_ONLY`；正确但无稳定性能收益标`NO_PERFORMANCE_GAIN`；完整生成失败标`NUMERICAL_FAILURE`并停止性能。只有全部数值通过且端到端可重复、收益超出合理波动才考虑`ACCEPT`。两个进程配对本身不构成强统计证明，自动summary保留NEED_MORE_EVIDENCE供人工复核，不自动认定成功。
