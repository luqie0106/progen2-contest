# 当前 FP32 integration 性能基线与瓶颈画像

2026-10-31。当前结论：原始 FP32 baseline 与 integration 的四负载 ABBA 共80次测量全部通过公开参考一致性，**整体耗时下降37.68%（1.605×）**。下一项优先建议是 MLP fc_in/fc_out 的真实输入原生 FP32 GEMM 候选筛选；本轮没有实施优化。

## 1. 运行身份、环境与错误说明

- 分支：`integration/fp32-optimized`；HEAD：`11e27f85bf3e64202c0e3772bf19571eae762a28`。A=`baseline`，B=`qkv_fp32_optimized`。两者在同一 checkout、同一环境运行。
- Torch `2.4.1`；`torch.version.hip=6.1.25065`；device `cuda:0`，名称 `BW`。Torch build config 同时报告 HIP Runtime 6.1.25085，原记录完整保留。
- 模型为 ProGen2-medium，实际 config、参数精度、27层安装身份、最终metadata及Torch构建信息在每个进程 runtime.json。模型config、pytorch_model.bin、tokenizer的服务端SHA256在manifest中；本地没有重新加载或独立验证权重内容。
- B的同进程检查确认27层grouped QKV、full-head/fused RoPE、Math SDPA、custom GELU及全模型FP32；compile/KV optimization关闭。A为原始FP32。
- 385个tracked源码文件的记录哈希与Git提交逐项相符；采集前后HEAD及原始工作区状态一致。工作区包含已知服务器产物以及本轮未提交脚本/报告，完整状态见下文。每个阶段前进程快照只代表快照时点，不能排除整个运行中的环境干扰。
- 原始目录：`/public/home/xdzs2026_b0651/progen2-contest/data/fp32-current/batch.8ByxOJ/session-4ttwak0u`。本地完整原包：`reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz`。
- 原包SHA256：`ead39ce86e9b8acbf73b5c4dcc14a33160484e6ad91d8e443084e07af0eb0f75`。原包内常规文件均与展开文件逐字节一致；原始文件和manifest未回写。
- **本次报错实际发生于离线summary，不是Profiler。** A1/B1/B2/A2、两次Profile、两次accounting退出码均为0；summary退出码为1，因为旧白名单误拒绝本轮新增文件。只修复离线脚本：继续要求工作区逐行一致，并只允许本轮精确路径。没有扩大通用文件类型豁免。
- 原driver退出码1及原summary.log保留；本地重新汇总通过不改写服务器原退出状态。无需重新采集。

完整 `git status --short`：
```text
?? checkpoints
?? fixed-attention-results.tar.gz
?? low-precision-evidence.tar.gz
?? precision-point-results.tar.gz
?? precision-review-results.tar.gz
?? reports/
?? tools/fp32_current_worker.py
?? tools/run_fp32_current_state.py
?? tools/summarize_fp32_current_state.py
?? tunableop_results0.csv
```

完整入口命令在 `*/command.json`，编排命令在manifest，各阶段完整stdout/stderr在同名log。正式Benchmark的原入口命令为：
```bash
python tools/benchmark_inference.py --submission baseline --warmup 3 --repeat 5 --measurement-timestamps --output-root <A阶段/raw>
python tools/benchmark_inference.py --submission qkv_fp32_optimized --warmup 3 --repeat 5 --measurement-timestamps --output-root <B阶段/raw>
```
计时外worker记录实际安装身份及输出；计时区间、同步与一致率算法保持原实现，不增加推理。A/B使用同一记录层。

## 2. 四负载正式 Benchmark

固定进程顺序A1→B1→B2→A2，每个进程每负载预热3次、计时5次。以下是完整负载开发Benchmark，区别于比赛要求的单次正式提交记录。每侧每负载10个样本，无挑选最快值。变化定义为B/A−1，负值表示耗时下降。

|负载|A mean s|B mean s|耗时变化|A same/total|B same/total|
|---|---:|---:|---:|---:|---:|
|load1_b1_l32_g256|9.509790|5.891117|-38.052%|2560/2560|2560/2560|
|load2_b8_l32_g256|9.451154|5.929160|-37.265%|20480/20480|20480/20480|
|load3_b4_l32_g512|19.062950|11.910632|-37.519%|20480/20480|20480/20480|
|load4_b4_l512_g64|2.481830|1.512332|-39.064%|2560/2560|2560/2560|

四负载均值之和：**40.505724→25.243241 s**；每侧40次测量总和：**405.057241→252.432414 s**；整体下降**37.6798%**，加速比**1.6046×**。这是本轮总耗时比，未叠加历史各分支百分比。

|负载/侧|median s|样本stdev s|CV %|
|---|---:|---:|---:|
|load1_b1_l32_g256 / A|9.523796|0.080372|0.845|
|load1_b1_l32_g256 / B|5.891919|0.015918|0.270|
|load2_b8_l32_g256 / A|9.463777|0.039055|0.413|
|load2_b8_l32_g256 / B|5.929353|0.046560|0.785|
|load3_b4_l32_g512 / A|19.067951|0.023520|0.123|
|load3_b4_l32_g512 / B|11.906578|0.023907|0.201|
|load4_b4_l512_g64 / A|2.476764|0.014161|0.571|
|load4_b4_l512_g64 / B|1.513616|0.003434|0.227|

### 逐次原始时间

下列按A1、B1、B2、A2的实际进程顺序列出全部样本；更高精度原值在measurements.csv与原始result.json。

**load1_b1_l32_g256**

|阶段|5次原始时间（秒）|
|---|---|
|A1|9.625173742, 9.625909724, 9.558524070, 9.520310410, 9.527282281|
|B1|5.877268279, 5.882433454, 5.871608763, 5.880501439, 5.871336943|
|B2|5.908217911, 5.901405291, 5.912078513, 5.903819559, 5.902503835|
|A2|9.430161606, 9.424190709, 9.428701761, 9.422313473, 9.535333229|

**load2_b8_l32_g256**

|阶段|5次原始时间（秒）|
|---|---|
|A1|9.462584754, 9.483295724, 9.494975728, 9.469438415, 9.466038794|
|B1|5.887946420, 5.891344370, 5.873982749, 5.888314001, 5.885108841|
|B2|5.978681394, 5.971884265, 5.967923113, 5.967362362, 5.979047815|
|A2|9.455102518, 9.464968256, 9.396094438, 9.368391798, 9.450650425|

**load3_b4_l32_g512**

|阶段|5次原始时间（秒）|
|---|---|
|A1|19.087814966, 19.082798422, 19.072992573, 19.075953842, 19.081277577|
|B1|11.882455517, 11.896681657, 11.894920643, 11.887218470, 11.885582186|
|B2|11.916473690, 11.943038357, 11.931953665, 11.941129882, 11.926869780|
|A2|19.050496899, 19.054486141, 19.062909194, 19.007879619, 19.052887388|

**load4_b4_l512_g64**

|阶段|5次原始时间（秒）|
|---|---|
|A1|2.473641686, 2.470122687, 2.470905779, 2.471718771, 2.475791133|
|B1|1.504951631, 1.512241031, 1.513473965, 1.509476354, 1.509164173|
|B2|1.515444441, 1.514909679, 1.515153040, 1.514749018, 1.513757846|
|A2|2.510576364, 2.503939844, 2.477737058, 2.479618254, 2.484250798|

### 配对、漂移与描述性区间

以相邻反序进程配对(A1,B1)、(A2,B2)比较阶段均值。两对中每个负载均改善；同序号重复的差值也完整保存在summary.json，但不当作10个独立进程配对。

|负载|第一对 B−A s|第二对 B−A s|A2/A1 漂移 %|B2/B1 漂移 %|描述性下降95%区间 %|
|---|---:|---:|---:|---:|---|
|load1_b1_l32_g256|-3.694810|-3.542535|-1.288|0.493|[37.495, 38.602]|
|load2_b8_l32_g256|-3.589927|-3.454062|-0.509|1.489|[36.640, 37.887]|
|load3_b4_l32_g512|-7.190796|-7.113839|-0.180|0.358|[37.351, 37.687]|
|load4_b4_l512_g64|-0.962575|-0.976422|0.760|0.327|[38.932, 39.194]|

四负载阶段均值和的B−A为−15.438108 / −15.086857 s。总体下降描述性bootstrap 95%区间为**[37.332%, 38.026%]**。固定seed=20261031、10000次按完整进程配对重采样，跨负载保留同一进程相关性。只有两个独立进程配对，区间非常弱、离散，不能当作严格硬件受控统计推断或稳定跨环境收益。

## 3. 精度与原始记录核对

**92,160/92,160公开参考token位置一致，80/80完整负载测量通过。** 本地逐次重新核对保存outputs与公开参考，并核对原始result.json、MEASURE_END的PID/负载/iteration/耗时；80条一致。无不一致token位置。B1/B8短窗口带/不带Profiler分别为8/8、64/64。这里证明的是公开生成结果一致，不声称logits逐位相同。

## 4. B1 / B8 短窗口Profiler摘要

两组原Profiler均已完成、Trace已导出，本地复跑既有accounting检查均通过。窗口为8个生成步骤，包含prefill，不是独立decode基准。命令对load1/load2分别为：
```bash
python -u tools/profile_inference.py --submission qkv_fp32_optimized --load <load1_b1_l32_g256或load2_b8_l32_g256> --profile-tokens 8 --measure-unprofiled --activities cpu+cuda --module-scopes --module-report --trace --output-root <该阶段/raw>
```

|指标|B1|B8|
|---|---:|---:|
|匹配无Profiler timing ms|189.792|189.363|
|带Profiler timing ms|386.065|380.757|
|带/不带 timing比|2.034|2.011|
|Trace contest_generate窗口 ms|405.656|402.017|
|捕获设备busy并集 ms|53.282|72.835|
|无捕获设备活动idle ms|352.374|329.183|
|busy/Trace窗口 %|13.135|18.117|
|Kernel活动数|4332.000|4609.000|
|Kernel launch API数|4332.000|4609.000|
|Host runtime API数|6880.000|6772.000|
|gpu_memcpy活动数|387.000|2.000|
|gpu_memset活动数|0.000|0.000|
|idle gap median us|49.440|47.840|
|idle gap p90 us|183.184|149.824|
|idle gap p99 us|218.166|213.421|
|主线程launch API累计范围 ms|26.823|28.626|
|Host runtime API并集 ms|37.072|35.411|

本轮Kernel均有唯一runtime correlation；launch数与Kernel数相等是本轮核对结果，不是一般假设。B1的387次copy活动与B8的2次copy不能用于推断内部搬运总量：copy也可由Kernel实现。每窗口均无已捕获gpu_memset类别活动，不推断所有初始化开销为零。

Trace busy/idle是在contest_generate内对捕获的kernel/copy/memset做区间并集及补集，不等同物理设备利用率，不是可回收的收益预算。Trace窗口含日志写入等，与profiled_wall_time_s取点不同。采集使该短窗口约翻倍，不能把81.88%–86.87%的捕获空档推广为正常推理的host瓶颈占比。

主线程按互斥优先级分区：

|范围（ms）|B1|B8|
|---|---:|---:|
|launch_api|26.823|28.626|
|sync_or_blocking_copy_api|5.131|5.232|
|other_runtime|5.117|1.554|
|aten_scope|119.894|120.539|
|unmarked|248.690|246.067|

unmarked不是纯Python，ATen范围不是纯Dispatcher；CPU作用域墙钟不是CPU消耗时间，也不能和DCU Duration相加。最大的两处gap在窗口首尾：B1约4.694/20.431ms、B8约6.281/20.842ms。无独立prefill/decode标注，不能称它们为主要decode bubble。其余完整gap排序在summary.json。

### 归属覆盖与守恒

|指标|B1|B8|
|---|---:|---:|
|模块事件覆盖率|72.79%|72.59%|
|模块时长覆盖率|88.57%|89.78%|
|设备活动|4719|4611|
|已归属|3435|3347|
|missing|1049|1057|
|ambiguous|208|180|
|模型外|27|27|

设备累计活动Duration为53.282/72.834ms，模块/算子已归属Self均为47.193/65.392ms。两组仍为partial：未归属、歧义和模型外活动没有人为分配。Accounting pass只表示已捕获数据守恒。下文带*为已知部分时长。

## 5. 模块与Attention内部的新排序

CPU/DCU Self每token统一除以8个生成步骤，包含prefill；B8不除以64个输出位置。下表都是同一批活动的不同视图，父子及类别/角色不能重复相加。

|实际类别|B1 CPU Self us/step|B1 DCU Self us/step|B8 CPU Self us/step|B8 DCU Self us/step|
|---|---:|---:|---:|---:|
|ProGenAttention|19545.98|909.44*|19390.26|1414.70*|
|ProGenMLP|2899.28|0.00*|2817.15|0.00*|
|Linear|12223.44|4590.30*|12032.52|6384.46*|
|LayerNorm|2564.60|188.56*|2517.79|223.24*|
|FusedNewGELU|3148.56|2.30*|3079.00|1.88*|

ProGenMLP的Direct设备Self为0表示设备活动落在子模块，不表示MLP没有成本。含后代Total的MLP为**23.777/31.723ms***，Attention为**20.117/30.555ms***：MLP是本轮已归属的最大主要计算块；两者差距小于未归属预算，不能把它当完整全量的确定排序。Linear是最大已归属类别。

|实际Linear角色|B1 DCU Self ms|B8 DCU Self ms|
|---|---:|---:|
|fc_in|12.807*|15.453*|
|fc_out|10.952*|16.255*|
|qkv_proj|8.267*|9.794*|
|out_proj|4.575*|9.444*|
|lm_head|0.123*|0.130*|

**Attention输出投影实际名为out_proj；fc_out是MLP的第二个线性层。** B1的QKV仍大于out_proj；B8两者接近。QKV占Attention已归属Total约41.09%/32.05%，out_proj约22.74%/30.91%，不能支持“输出投影已成为单独主导Attention瓶颈”。这些是partial分母内描述性占比，不是完整归属百分比。

### Attention Direct ATen

只统计最具体模块为ProGenAttention的原始module_ops，不混入Linear子模块。

|Direct算子|B1 calls|B1 DCU Self ms|B8 calls|B8 DCU Self ms|
|---|---:|---:|---:|---:|
|aten::cat|378|3.562*|378|5.640*|
|aten::bmm|432|2.019*|432|2.620*|
|aten::_softmax|216|0.929*|216|1.583*|
|aten::copy_|27|0.104*|108|0.789*|
|aten::tril|27|0.237*|27|0.270*|
|aten::add_|27|0.113*|27|0.128*|
|aten::fill_|54|0.106*|54|0.113*|
|aten::masked_fill_|27|0.061*|27|0.060*|
|aten::logical_not|54|0.060*|54|0.063*|
|aten::mul|432|n/a|432|n/a|
|aten::contiguous|27|0.000*|27|0.000*|
|aten::clone|27|0.000*|108|0.000*|
|aten::transpose|216|n/a|216|n/a|

QK与AV合并为432次bmm，无法可靠独立拆分；bmm+softmax已知2.948/4.203ms，cat+copy_为3.666/6.429ms。Attention链有碎片化线索，但布局/拼接仍更值得一并调查，不能只看Softmax。scale相关mul有432次但原生设备归属缺失；mask相关tril/fill/add/logical_not只按原始事件列出，不把所有小算子强行当mask。
B1/B8仍有clone/contiguous/transpose，设备Self为0或缺失不代表相关子事件没有搬运成本。cat混有不同用途，不把378次全部叫KV或RoPE；copy_也不全部叫SDPA打包。
RoPE和激活的原生模块归属不完整。另按源码精确符号核对（不恢复/替代模块归属）：每窗口_rotary_kernel=432次、_gelu=216次；累计Kernel时长B1为1.092/0.605ms，B8为1.225/1.122ms。故不能用GELU类别的0.018/0.015ms断言激活实际成本近零。

## 6. 与旧integration/profile相比

历史对照为short.MAyMLL（40c8d8c、rope_fp32_fused_mlp），原始资料仍在data/profile-review-MAyMLL。其后还有full-head RoPE等组合变化，故下列是跨次观测，不是grouped QKV单因素ABBA。

|指标|旧B1→当前B1|旧B8→当前B8|
|---|---|---|
|Kernel数|5412→4332（−1080）|5689→4609（−1080）|
|Attention cat调用|810→378|810→378|
|Attention copy_调用|675→27|756→108|
|cat+copy_ DCU Self ms*|9.655→3.666|13.475→6.429|
|QKV DCU Self ms*|8.458→8.267|9.966→9.794|
|out_proj DCU Self ms*|4.724→4.575|10.030→9.444|
|Attention CPU Self ms|201.77→156.37|207.44→155.12|
|主线程launch API范围 ms|33.557→26.823|31.293→28.626|

已观测减少主要出现在Attention拼接/复制及Kernel数量；QKV线性本身的设备时长没有显示数量级下降。QKV占Attention比例也不应预设会下降：Attention其它部分降得更多时，它反而可能相对上升。前后归属覆盖率不同、Profiler扰动不同，不能称上述时长差为已验证正常推理收益。

旧Trace的捕获busy比约16.23%/23.89%，当前约13.13%/18.12%；无Profiler时B1/B8本轮都是约0.189s，采集窗口约0.40s。不能由空档比例上升推导生产host submission占比上升；本轮launch API绝对范围反而下降。MLP/GEMM仍是较强候选，旧的具体热点比例和瓶颈预算需换成本轮数据。

不能继续直接沿用：旧integration的26.91%总收益、旧cat/copy_热点大小、旧Kernel数量/launch比例、旧QKV或输出投影占比、旧模块覆盖率。不能把历史分支提升相加，也不能把partial的GELU低数值当完整成本。

## 7. 下一项实验建议及证据等级

**P0是值得先实验的方向，不是已证明可加速的实现。当前保持FP32集成基点，不开发或合入任何新优化。**

|优先级|候选|证据与下一步|
|---|---|---|
|P0|MLP fc_in/fc_out真实输入FP32 GEMM候选筛选|Confirmed：本轮已归属23.758/31.708ms，最大线性角色组合。Inferred：先按真实prefill/decode输入筛原生候选，区分GEMM与copy/epilogue，再低开销接入、模型ABBA；收益Unknown。|
|P1|Attention链融合及布局/拼接|Confirmed：cat/copy_残留3.666/6.429ms，bmm/softmax2.948/4.203ms；Inferred：减少布局与提交比只改Softmax更有证据。不能将两段直接当可回收收益。|
|P1|Attention out_proj|Confirmed：B8接近QKV，B1明显小于QKV；不是新的单独主导热点。若继续，只走真实输入原生候选筛选 → 低开销接入 → 模型ABBA。|
|P1|Host launch / Python / ATen dispatch减少|Confirmed：约4.3k/4.6k launch、主线程26.8/28.6ms API范围；Inferred：计算优化后值得独立研究低开销提交。Unknown：无Profiler因果收益、纯Python/Dispatcher比例、相对生产占比变化。|
|P1|GEMM辅助copy与小Kernel|Confirmed：B1大量gpu_memcpy，B8仍有copy_相关Kernel；需真实correlation逐项确认，再决定是否实验，不能凭名称推断具体张量。|
|Stop|固定solution 8880 + Python逐模块Tunable开关|用户已给出既有失败结论；本轮不恢复，不把它作为P0的接入方案。|
|Hold|直接合并FP16/BF16|low-precision-review仍在full-batch cross-generation precision boundary tracing；无完成结果，不推荐合并。|
|Hold|继续单独打磨RoPE/GELU设备算术、默认启用KV或compile|本轮没有支持改变默认方案的新证据；小算术Kernel不是最大的已观测设备计算。|

B1更应关注小batch下的提交及GEMM辅助搬运，B8的out_proj/MLP绝对设备成本更大；这是热点差异的Inferred方向，不是分别已验证的最优实现。设备关键路径、带宽饱和、allocator根因以及主要decode bubble仍为Unknown。

## 8. 原始产物、复算与验证

- 原始包与全部展开文件在data/fp32-current；其日志、result.json、outputs.json、runtime.json、模块/设备/算子CSV、hierarchy、Trace完整保留。
- `reports/fp32-current-evidence/summary.json`：全精度统计、配对、原环境及原始metadata、模块/角色/Direct与gap排序。
- `reports/fp32-current-evidence/measurements.csv`：全部80次时间和same/total。
- `reports/fp32-current-evidence/audit.json`：逐文件SHA256、385源码核对、80条日志/输出核对、两组重新accounting、host分区与源码符号计数。
- `reports/fp32-current-evidence/profile-B1-launches.json`和B8对应文件：唯一关联的逐launch资料。
- `tools/summarize_fp32_current_state.py`、`tools/audit_fp32_current_state.py`为离线脚本。采集脚本保持本轮原始版本记录，原Profiler/Benchmark/模型均未修改。
- 自动生成的evidence/report.md是全部明细；最终优先级以本报告为准。RUNBOOK.md保留原运行说明和启动历史，不再要求重跑。

原始正式包、首次启动失败包以及两版采集交付包一并归档于 `reports/fp32-current-evidence/artifacts/`。首次在新checkout复算时，audit会从正式包恢复缺少的原始文件，并逐字节核对已有文件。采集器固定11e27f8，仅作历史采集入口存档；存档提交后的HEAD不能冒充该次测量身份。

本地复算（仅读取回传数据，不执行推理）：
```bash
cd /Users/hualaiwu/Documents/progen2_contest
python3 tools/audit_fp32_current_state.py data/fp32-current/batch.8ByxOJ/session-4ttwak0u --archive reports/fp32-current-evidence/artifacts/batch.8ByxOJ.tar.gz --output reports/fp32-current-evidence
python3 tools/summarize_fp32_current_state.py data/fp32-current/batch.8ByxOJ/session-4ttwak0u --output-dir reports/fp32-current-evidence
```

本轮实际DCU采集、服务端accounting、本地原始输出/日志/源码审核和离线复算已分别完成。受保护文件与11e27f8逐字节一致；本轮结束于报告，不实施下一项优化。本次存档提交不构成新的硬件测量；实测运行身份仍固定为11e27f8。
