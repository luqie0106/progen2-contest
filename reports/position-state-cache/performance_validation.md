# 性能验证与证据边界

## 本轮结果

**MICROBENCH_GAIN_ONLY，暂不合并。** 第二轮`session-1p01qmt3@e34c174`真实DCU微基准与80次完整ABBA全部完成，原始输出/计时已离线复核；原session未回写。详见[第二轮DCU复核](benchmark_review.md)、[逐次测量CSV](review-session-1p01qmt3/measurements.csv)及[audit.json](review-session-1p01qmt3/audit.json)。

| 指标 | 实际证据与边界 |
|---|---|
| Position正确性 | GPU位置检查通过；数值A/B各4608/4608；正式80次共92160/92160 |
| 命中微基准 | host enqueue中位约29.3–29.8µs降至17.5–17.8µs，约快40% |
| 扩容成本 | 约35.2–35.7µs，高于原arange；生产context limit1024已预分配8KiB |
| launch API | 单操作Profiler原/hit/growth为1/0/1；hit为not_observed，不把API计数当设备kernel类别数 |
| B1/P32/G256 | 完整生成均值约−1.50%，两对均更快 |
| B8/P32/G256 | 约+0.32%，两对方向不一致 |
| B4/P32/G512 | 约+0.60%，两对均更慢 |
| B4/P512/G64 | 约−0.29%，两对方向不一致 |
| 四负载均值和 | 25.358885→25.355587s，仅−0.013%，不是官方比赛得分 |
| 更多会话稳定性 / 原因归属 | Unknown，只有两个进程配对，无新整模型Profiler，不能确定亚百分比变化根因 |

**Confirmed：** 局部微基准收益成立，完整负载改善不统一。**Contradicted：** 少一个位置launch必然改善所有负载。原型不应据此默认启用。

## 本轮实际测量流程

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
