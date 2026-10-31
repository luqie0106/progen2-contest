# 原始 FP32 Baseline 与集成候选：四负载 ABBA 对照

审查日期：2026-10-31。用户在海光 DCU 运行，本地只离线复核已有记录；
没有新推理、Profiler、优化实现修改或 main 合并。

**结论：本轮完整 FP32 集成候选相对原始 Baseline，实测总耗时下降26.9089%，
加速比1.36816×。四负载两次配对均正向，80次测量的Token一致率全部100%。**
本轮支持四负载均有一致收益方向，不等于任意环境的固定收益或比赛最终评分。

## 版本、来源及完整性

- 分支：`integration/fp32-optimized`；四阶段均为提交 `0aeb59871bf593120dd5ccad3234e27fb1d7e225`。
- 该提交仅在已验证运行时 `48777bcc869c3f3eaa32d29a5b560f40b61069da` 上增加文档。
- A 为原始 `baseline`，源码与初始提交 `92dcdaa` 逐字一致；B 为 `rope_fp32_fused_mlp`。
- 服务器使用 `tools/benchmark_inference.py --submission <入口> --device cuda:0 --warmup 3 --repeat 5`。
- 固定已有四负载，顺序A1→B1→B2→A2，四个独立进程，无重叠；每负载3次预热、5次测量。
- 总计48次预热、80次测量；测量比较92160/92160个字符位置。重复位置不算独立统计样本。
- 四阶段status均completed，提交、分支、目标路径、负载、Token统计、日志六位小数与JSON逐次计时全部核对。
- 四阶段工作区记录仅有未跟踪checkpoints；7个已保存来源文件的SHA-256与该提交逐一一致，包含Baseline、组合入口、RoPE/GELU kernel、Benchmark、public_test和固定测试数据。
- 原始压缩包：`abba.XEZzyH.tar.gz`，22,099字节；SHA-256：
  `488bc844326985ce3ea4ba2cad84965fe3b61b70b83347396295577e37e1ca59`。
- 原始文本文件逐字保存在[original/abba.XEZzyH](original/abba.XEZzyH)，文件哈希清单、精确数据和复算统计见[analysis.json](analysis.json)。

服务器本轮目录：`/root/progen2-contest/data/baseline-vs-fp32-integrated/abba.XEZzyH`。
该服务器入口是软链接，日志中的实际路径前缀为
`/public/home/xdzs2026_b0651/progen2-contest`；核对时只对这一已知前缀做等价映射，
结果目录后缀与保存路径严格一致，没有选用旧结果。

## 环境与实际启用项

四份environment.json内容完全相同：同主机worker-0、BW/gfx936、Python3.10.16，
厂商Torch2.4.1+das.opt2.dtk2504、HIP6.1.25065、Triton3.0.0+das.opt4.dtk2504、
Transformers4.46.3、Tokenizers0.20.3、Accelerate1.5.2、NumPy1.24.3。
完整Torch构建配置、设备属性和Python路径均保存在各阶段environment.json。

初始环境检查验证权重大小3,060,333,315字节及完整SHA-256
`545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2`。
每阶段环境检查均通过，但没有声称每阶段重验了完整权重哈希。

A的实际metadata为starter_fp32_baseline，FP32、原始Attention与动态KV；没有组合优化标记。
B的最终metadata确认FP32、Math SDPA、native QKV、RoPE Cache、Expanded Table、
FP32 RoPE Fusion及27层custom GELU，且compile_enabled=false、kv_cache_optimization=false。
构造中父类打印的MLP数量0是安装前快照；最终metadata为27/true，统计记录也保存最终状态。

CompileRecorder没有可用的torch.compile session，128个调用记录（含预热）均无错误。
这不代表Triton kernel完全没有JIT编译；本测量采用预热后的既有计时规则，不报告冷启动收益。
没有Profiler或Trace；不从本轮推断kernel数、CPU/设备时间或各优化的独立贡献。

## 四阶段逐次测量（秒）

原始JSON保留全部精度数值；下表六位小数仅用于阅读，计算使用JSON原始值。

|负载|阶段|第1次|第2次|第3次|第4次|第5次|阶段均值|
|---|---|---:|---:|---:|---:|---:|---:|
|load1_b1_l32_g256|A1|9.295717|9.287230|9.283466|9.281273|9.282183|9.285974|
|load1_b1_l32_g256|B1|6.931696|6.915346|6.913261|6.919258|6.920497|6.920011|
|load1_b1_l32_g256|B2|6.930889|6.929441|6.933153|6.927705|6.922008|6.928639|
|load1_b1_l32_g256|A2|9.601290|9.610029|9.603947|9.605259|9.593912|9.602887|
|load2_b8_l32_g256|A1|9.271610|9.246976|9.237596|9.250526|9.247444|9.250830|
|load2_b8_l32_g256|B1|6.809836|6.797132|6.810351|6.809062|6.812715|6.807819|
|load2_b8_l32_g256|B2|6.818563|6.813286|6.814336|6.815264|6.818832|6.816056|
|load2_b8_l32_g256|A2|9.540551|9.565812|9.449241|9.458078|9.452486|9.493234|
|load3_b4_l32_g512|A1|18.667246|18.614412|18.880564|19.112257|19.062930|18.867482|
|load3_b4_l32_g512|B1|13.728170|13.886460|13.892730|13.890785|13.875466|13.854722|
|load3_b4_l32_g512|B2|13.911172|13.911308|13.938894|13.933033|13.903793|13.919640|
|load3_b4_l32_g512|A2|19.059998|19.038870|19.012913|19.022539|19.032243|19.033313|
|load4_b4_l512_g64|A1|2.512358|2.463118|2.454822|2.454422|2.457516|2.468447|
|load4_b4_l512_g64|B1|1.780149|1.781218|1.783683|1.783288|1.783896|1.782447|
|load4_b4_l512_g64|B2|1.788905|1.787725|1.786226|1.789826|1.789841|1.788504|
|load4_b4_l512_g64|A2|2.468940|2.470070|2.470972|2.467816|2.471315|2.469822|

## 各版本十次测量的合并统计

A十次=A1五次+A2五次，B十次=B1五次+B2五次。
标准差为样本标准差（ddof=1），包括进程间漂移，不是均值置信区间。
Token一致率为每个负载所有阶段/测量均100%。

|负载|A均值±标准差 s|B均值±标准差 s|耗时下降|加速比|Token一致率|
|---|---:|---:|---:|---:|---:|
|load1_b1_l32_g256|9.444430 ± 0.167121|6.924325 ± 0.007162|26.6835%|1.36395×|100%|
|load2_b8_l32_g256|9.372032 ± 0.133279|6.811938 ± 0.006192|27.3163%|1.37582×|100%|
|load3_b4_l32_g512|18.950397 ± 0.173989|13.887181 ± 0.059326|26.7183%|1.36460×|100%|
|load4_b4_l512_g64|2.469135 ± 0.016571|1.785476 ± 0.003533|27.6882%|1.38290×|100%|

每负载10次数据中，最慢B仍快于最快A，两个版本的本轮测量范围均不重叠。
这支持本轮明显且同向的收益，不证明跨环境的统计稳定性。

## 两次配对和漂移

配对1=B1/A1；配对2=B2/A2。正的“下降”表示集成版更快；
A2/A1、B2/B1的正变化表示后一个同版本进程更慢。

|负载|配对1耗时下降|配对2耗时下降|A2相对A1变化|B2相对B1变化|
|---|---:|---:|---:|---:|
|load1_b1_l32_g256|25.4789%|27.8484%|+3.4128%|+0.1247%|
|load2_b8_l32_g256|26.4086%|28.2009%|+2.6203%|+0.1210%|
|load3_b4_l32_g512|26.5683%|26.8670%|+0.8789%|+0.4686%|
|load4_b4_l512_g64|27.7908%|27.5857%|+0.0557%|+0.3398%|

Baseline在B1/B8负载的进程间漂移分别约+3.41%/+2.62%；因此后一次配对收益更大，
不能把较大的第二次配对值当作固定收益。长生成A1测量范围也存在进程内变化，
所有原始测量均保留，没有删除慢样本或用最优值替代均值。

该漂移没有改变收益方向：每个负载两次配对下降均约25%–28%，远大于已观察的同版本变化，
且A/B范围不重叠。本轮未发现Token错误、版本/软件环境不一致、计时非有限值、
进程重叠或无法解释的记录冲突；保留漂移限定后报告本轮观测收益。
ABBA不保证消除非线性漂移，没有频率/温度/功耗时间序列来解释漂移原因。

## 四负载总耗时与计算

所有统计只使用本轮原始计时，不叠加历史分支的百分比。

```text
每负载耗时下降 = 1 - mean(B的10次) / mean(A的10次)
每负载加速比   = mean(A的10次) / mean(B的10次)
总体耗时下降   = 1 - sum(B的全部40次) / sum(A的全部40次)
总体加速比     = sum(A的全部40次) / sum(B的全部40次)
```

|阶段|四负载各五次计时之和 s|
|---|---:|
|A1|199.363665886|
|B1|146.824998403|
|B2|147.264201466|
|A2|202.996278460|

- A共40次：**402.359944346s**。
- B共40次：**294.089199869s**。
- 减少：**108.270744477s**，整体耗时下降 **26.908927%**。
- 整体加速比：**1.368156×**。
- 两次四负载配对总耗时分别下降 **26.3532%**、**27.4547%**，方向一致。

总和按这四负载及各10次的样本构成加权，不是四个下降百分比的简单平均，
不等于比赛评分。工具purpose明确为diagnostic_benchmark_not_contest_record；
它不是run_recorded_test.sh每负载一次预热/一次计时的正式提交记录。

## 结论边界与后续基点

本轮四个负载均有一致收益方向，整体实测下降26.91%，足以作为当前FP32候选相对原始Baseline
的统一性能基准。可以继续从该候选出发优化；无需合并main，也不代表进入比赛收尾。

每版本只有两个独立进程；五次进程内重复不作为五个独立进程样本，不给显著性或跨环境保证。
四份ps快照未见Python进程，只代表快照时可见进程状态，不证明运行全程不存在外部争用。
本轮重验生成Token一致率；没有重新采集完整logits，其既有证据见NWt1UW报告。
后续更改运行时仍需独立验证精度和相对此基点的增量性能。

本次提交仅增加本报告、原始文本记录、统计和离线复算代码；不改模型、生成、Baseline、
Benchmark、Profiler、任何优化实现或固定测试输入。

## 原始日志和复现

- A1：[运行日志](original/abba.XEZzyH/A1/run.log)、[环境](original/abba.XEZzyH/A1/environment.json)、[阶段检查](original/abba.XEZzyH/A1/check.log)。
- B1：[运行日志](original/abba.XEZzyH/B1/run.log)、[环境](original/abba.XEZzyH/B1/environment.json)、[阶段检查](original/abba.XEZzyH/B1/check.log)。
- B2：[运行日志](original/abba.XEZzyH/B2/run.log)、[环境](original/abba.XEZzyH/B2/environment.json)、[阶段检查](original/abba.XEZzyH/B2/check.log)。
- A2：[运行日志](original/abba.XEZzyH/A2/run.log)、[环境](original/abba.XEZzyH/A2/environment.json)、[阶段检查](original/abba.XEZzyH/A2/check.log)。

每阶段原始result.json位于该阶段results唯一子目录；完整相对路径和文件哈希见analysis.json。
提供的原始文本目录包含压缩包全部文件内容，未改写日志或JSON。
原始commits.txt包含git log输出的缩进空行，使用仅针对该文件的whitespace属性保留原字节。

在仓库根目录，使用原始压缩包进行只读离线复算（不需要Torch/DCU、不启动推理）：

```bash
REVIEW_OUTPUT=$(mktemp -d)
python3 docs/analysis/baseline-vs-fp32-XEZzyH/analyze.py \
  data/data/abba.XEZzyH.tar.gz --output "$REVIEW_OUTPUT"

python3 - "$REVIEW_OUTPUT/analysis.json" <<'PYCOMPARE'
import json, sys
from pathlib import Path
archived = json.loads(Path('docs/analysis/baseline-vs-fp32-XEZzyH/analysis.json').read_text())
rebuilt = json.loads(Path(sys.argv[1]).read_text())
assert archived == rebuilt
print('PASS: archived statistics match recomputation')
PYCOMPARE
```

压缩包路径可替换为原始abba.XEZzyH.tar.gz的实际位置。复算检查环境完全一致、
7个来源文件哈希、初始Baseline来源、阶段顺序、实际metadata、80条原始计时与日志、
92160个字符位置的一致率，以及全部文件哈希；任何断言失败都停止，不生成正式结论。
