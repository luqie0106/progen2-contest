# 当前 FP32 剩余瓶颈测量

本轮以远端 `integration/fp32-optimized@73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`
为起点，入口为 `submission -> long_kv_attention`。复用已有 Graph 短窗口工具的
真实合并历史。当前计算源码与该集成版本相同。现有用户未跟踪文件保留。

## 已确认

- Joined GEMM 已用 max autotune。`compile_options()` 显式设置
  `max_autotune=True`，覆盖构造阶段预热的 M=1/4/8。全局 config 显示 false
  不代表这次 compile 没有使用覆盖选项。
- 已有同环境实测显示生成 Triton FP32 GEMM。权重 `[10752,1536]`、stride
  `[1536,1]`，无额外布局转换 kernel。原始证据在
  `docs/analysis/joined-gemm-inductor/FINAL.md`。本轮保存实际加载 wrapper
  及环境供核对，不从新版 PyTorch 推断 backend。
- Capacity-288 attention 的 grid 为 `B*16`，B1/B8 分别为 16/128 CTA。
  相对 80 CU 的实际活跃波浪、驻留 CTA、带宽和 occupancy 待测。
- 该 kernel 的时间轴补至 512、head dimension 补至 128。K/V 实际加载只到
  容量 288、维度 96，容量内不可见位置仍加载。255 次 decode 的可见长度为
  33..287，均值 160，逻辑 KV 加载中 44.44% 对应不可见位置。
  这不是实际 HBM 流量或完整生成收益。
- 长 KV + compiled prefill 已限定 B4/L512，最新四负载结论仍为 NO_GAIN。
  Load 4 +3.1926%，Load 1 -1.0851%。当前没有证据证明每层 wrapper 开销解释
  Load 1 回退，不为这次研究重复旧实验。

## 本轮采集

```bash
bash tools/run_current_fp32_bottlenecks.sh
```

四个完整公开请求均保留原始长度、生成数和容量。每负载一次带边界事件的无
profiler 诊断生成，再在完整生成的早、中、晚各采 8 次 replay。检查完整
Token、Graph capture 和设备状态推进。边界 replay 不纳入离线时长汇总。

另采一次辅助 eager `_step`，以原生 CPU correlation 和父链记录真实调用点的
设备事件，保存逐层诊断值。它不进入性能计时，完成后恢复所有包装并 reset。
Graph replay 只按唯一实测符号对应关系列辅助表。缺失 grid/block、符号同名或
correlation 歧义时保留 unresolved。eager 逐层时间不能写成 Graph 逐层时间。

离线摘要包含每类已观测设备活动、完整 kernel CSV、图内活动区间并集、图间
记录间隔及主机 API 时间线。另有无 profiler 的完整 decode device span 和
逐次 replay 主机提交时间。主机与设备时间不相加。记录间隔不能证明物理
空闲，短窗口不能自动外推 Amdahl 比例或完整生成收益。

成功和失败均写退出码，复用 `run_storage.set_run_permissions` 统一本轮权限，
再生成可下载 tar。所有产物位于
`/public/home/xdzs2026_b0651/results/current-fp32-bottlenecks/`。

## 候选准入

| 待测方向 | 进入实现所需证据 | 理论边界与主要成本 |
| --- | --- | --- |
| B8 capacity-288 按有效长度分块 | 当前 attention 时间占比和早晚负载差异支持 | 逻辑 KV 多读 44.44%，完整生成上限还需要实测占比；可复用 B4 内核，需完整 FP32/Token/Graph 验收 |
| B1 额外 KV 并行 | attention 显著且低 CTA 并行确为限制 | 最多节省其可归因时间；新增 partial softmax 合并和额外流量，成本中等 |
| 跨 token Graph 调度 | 无 profiler 的 span 和采集记录支持真实可避免调度空档 | 上限为真实可消除空档占比；跨步状态、尾数和生命周期成本较高 |

当前均待 DCU 测量，未实现新计算候选、未做快筛或正式 ABBA。旧 Graph
单 token 合并、静态 KV 替代动态长度、旧 GEMV/rocBLAS 枚举和低精度方向不重复。
测量支持后再确定候选与门槛，正向完整生成快筛才进入正式验证。

## 采集阻塞与定向修正

服务器本轮目录为 `20261103T070921Z-CMPfK8`。用户回传日志显示 B1/B8 已完成，
Load 3 完成前两个窗口后，在 replay 504 开始的窗口内长期阻塞。GDB 主线程栈
停在 `libgalaxyhip.so.5 -> hipGraphLaunch -> CUDAGraph::replay`，10 秒内累计
CPU 时间未增长。完整原包尚待回传，当前无法确定 runtime 内部等待的根因。

原采集器在窗口开始前未排空之前提交的设备工作，这允许先前请求内的 replay
与新启用的采集重叠。定向修改只在本轮诊断窗口的开始前和停止采集前同步，
增加边界阶段日志与 progress.json，并逐窗口保存已完成清单。该修改的 DCU
效果待确认，保持旧工具默认调用行为与无 profiler 的完整生成诊断计时方式。
排空队列改变了窗口起始状态，后续采集仍不能直接证明正常生成中的设备空闲。

已完成负载可显式离线复用，无需为汇总重跑 DCU。

```bash
python tools/review_current_fp32_bottlenecks.py \
  /public/home/xdzs2026_b0651/results/current-fp32-bottlenecks/20261103T070921Z-CMPfK8/measurement \
  --load load1_b1_l32_g256 --load load2_b8_l32_g256
```

此时写 `partial-summary.json`，保留整轮未完成状态。缺失负载仍待测量。
