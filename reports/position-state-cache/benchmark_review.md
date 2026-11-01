# 第二轮DCU结果：session-1p01qmt3

2026-11-01。**结论：MICROBENCH_GAIN_ONLY；暂不合入集成分支。** 缓存命中本身更快、公开参考Token全部相同；完整生成只有B1在两组配对均改善，其余负载没有一致的加速，四负载均值之和几乎持平。该标签不否认本轮B1的局部端到端改善，而是拒绝把它推广成整体优化成功。

## 身份与完整性

- 原始回传：`data/position-state-cache 2/session-1p01qmt3`；只分析此目录，没有混用其中保留的旧失败session。
- 实际运行`feat/position-state-cache@e34c174eb9429f9756983f357f47f69ca677f71e`；基线`8a0d526`。Torch2.4.1/HIP6.1.25065，设备名BW，接口cuda:0。
- A=`qkv_fp32_optimized`，B=`position_state_cache`，均为FP32、Math SDPA、native布局、27层grouped QKV/full-head fused RoPE/custom GELU；KV优化/compile关闭。B的Position cache启用，A没有。
- `manifest.status=completed`；position-values、numerical-A、numerical-B、micro、A1、B1、B2、A2全部退出0。此次没有请求整模型Profiler或Trace。
- 本地离线检查127个已记录源码/输入文件SHA256与运行提交内容相符；各进程模型源文件哈希、model_config、Torch/HIP/device一致；重算80条计时及全部保存输出，统计与原summary一致。
- 原模型文件哈希`34fc2e84dae2d8558c0acc3bcbb0bcc7a7420cce885de6ddb780e3e57ecb5e10`。模型资产哈希在原manifest；本地没有重新读取服务器权重或核验运行期间所有外部竞争。

**Confirmed：** 上一轮JSON配置身份比较修复后，本轮A1顺利完成。当前只是原型加诊断工具修复，没有增加新的优化变量。

## 完整数值一致性

数值gate：A/B分别四负载4608/4608。正式ABBA：四进程×四负载×5次，**80/80次全部一致，共92160/92160个比较位置**。本地逐条对照保存outputs、原官方reference_outputs、原result.json及worker捕获耗时，全部一致。没有只相信exact_match标志，也没有放宽数值容差。

这些结果证明本轮公开完整生成Token相同，不声称logits逐位相同或所有未知输入都已覆盖。设备迁移/并发支持范围仍按实现说明，不因公开负载通过而自动扩展。

## 完整Benchmark

进程顺序A1→B1→B2→A2；每负载每进程warmup3、repeat5。每侧每负载10次，全量使用，无挑选。变化=(B/A−1)×100%，负数为候选耗时下降。

| 负载 | A mean s | B mean s | 耗时变化 | 第一对A1/B1 | 第二对A2/B2 |
|---|---:|---:|---:|---:|---:|
| B1 / P32 / G256 | 5.968324 | 5.878999 | −1.497% | −1.824% | −1.166% |
| B8 / P32 / G256 | 5.941812 | 5.961072 | +0.324% | +0.651% | −0.001% |
| B4 / P32 / G512 | 11.921932 | 11.993159 | +0.597% | +0.613% | +0.581% |
| B4 / P512 / G64 | 1.526818 | 1.522358 | −0.292% | +0.039% | −0.621% |

四负载均值之和为25.358885→25.355587s，变化**−0.0130%**，几乎持平。这只是该汇总口径，不是官方比赛得分或跨环境加速承诺。

每次时间及same/total在[measurements.csv](review-session-1p01qmt3/measurements.csv)；原始输入哈希、各进程均值、样本标准差、漂移和复核结果在[audit.json](review-session-1p01qmt3/audit.json)。

| 负载 | A2相对A1漂移 | B2相对B1漂移 |
|---|---:|---:|
| B1/P32/G256 | −0.778% | −0.113% |
| B8/P32/G256 | +0.399% | −0.252% |
| B4/P32/G512 | −0.579% | −0.611% |
| B4/P512/G64 | +0.676% | +0.011% |

**Confirmed：** B1两组都更快；长生成两组都更慢；B8和长上下文两组方向不一致。**Unknown：** 多次独立会话后的稳定收益、这些亚百分比变化的原因和可重复性。只有两个进程配对，5次进程内重复不等于5个独立进程实验，不能由此给出强置信结论。

## 微基准

每模式50次。下表为host enqueue中位数，单位µs；不含原始表构造，growth包含本次扩容；测量边界同步与event计时不属于runtime get。

| offset/length | 原arange | hit | growth | 主机launch API 原/hit/growth |
|---|---:|---:|---:|---|
| 0/32 | 29.336 | 17.725 | 35.355 | 1/0/1 |
| 32/1 | 29.365 | 17.555 | 35.506 | 1/0/1 |
| 0/512 | 29.790 | 17.750 | 35.710 | 1/0/1 |
| 512/1 | 29.540 | 17.485 | 35.220 | 1/0/1 |

**Confirmed：** hit的host enqueue中位数下降约40%，growth比原构造慢；CPU process time及含等待完成时间也在原micro/result.json单列。本轮模型context limit1024，生产预分配位置表8KiB，正常生成不走growth。

hit的API统计状态是not_observed；不能把0泛化为全部设备活动都为零，API计数也不是设备kernel类别计数。get源码只做view/元数据操作，与没有捕获launch相容。本次未采集整个模型新的逐事件Profiler，不能声称已经直接测出完整生成每步减少一个kernel或定位了回退原因。

微基准enqueue时间包含独立测量环境与Python路径；不能把约12µs乘G直接当作可兑现的生成节省，也不能把B1约89ms改善全部归给该单操作差额。

## 决策

- **保留分支，不合并/默认启用。** 公开数值通过，局部操作收益成立；当前完整四负载没有共同稳定收益。
- 不建议立即增加缓存管理架构或混入其他优化以追求更好数字；本轮没有改运行时。
- 若只关注B1，可再做新的独立会话、交替进程顺序复测；同时保留长生成负载作为回退检查。此为可选后续，不自动占用DCU。
- 若比赛以四负载整体表现为目标，目前投入优先级低于更有设备热点/端到端证据的方向。没有证据把亚百分比回退归因于特定kernel、Python、温度或其他进程。

离线复现（输出目录必须新建，不覆盖原session）：

```bash
cd /Users/hualaiwu/Documents/progen2_contest
python3 reports/position-state-cache/review_saved_session.py \
  --session 'data/position-state-cache 2/session-1p01qmt3' \
  --out /tmp/position-second-review-new
```

原始产物未修改。报告及CSV为派生复核结果，不冒充重新进行的DCU测量。
