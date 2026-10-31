# RoPE FP32 独立融合实验结果

2026-10-30。测量运行时提交为 `c88d1da0da40ad5938f37017ebef8615d4c8a002`，
分支 `feat/rope-fp32-fused`，基点为 `exp/fp32-combined` 的
`f881ea36bb6c9b1d68bfc25b0f15d6d970c89113`。
服务器采集和运行由用户执行，本地只复核保存的结果。本文及 results.json 为结果记录，
不修改运行时、基线文档、Profiler 采集框架、归属算法或 Benchmark 规则。

## 结论

同环境四负载完整生成一致，单独 RoPE 张量位模式一致，目标产物保留整数符号位翻转、
两次 FP32 乘法和一次加法。两轮反序 Benchmark 的80次正式计时均100%一致；
计时总和294.814163→288.467026秒，下降2.1529%，各轮各负载均有收益。
这不是官方比赛测量，也不承诺其他环境/负载有相同收益。

B8/8 Token短窗口（含prefill）：432次RoPE apply由每次6个Kernel降至1个，
RoPE Kernel2592→432；全窗口Kernel和host launch均9361→7201，减少2160（23.0745%）。
已关联标注支持缩减来源就是旋转范围内的neg、stack拷贝、mul/add。
没有据Kernel名或GPU时间包含关系推断语义，没有将设备标注当作计算Kernel。

瓶颈观察：旋转与提交开销降低，但host范围开销和设备空档仍明显；Linear仍是已归属
DCU Self最大的类别。两组模块报表均partial，融合组覆盖率更低，不能精确归因所有剩余
设备热点或从模块Self差额计算融合收益。无需为本实验修改归属算法来补齐数值。

## 环境、精度和代码边界

BW，gfx936:sramecc+:xnack-，Torch2.4.1/HIP6.1.25065，厂商Triton3.0.0。
两入口均FP32、sdpa-math、native；27层共享原Expanded表。
只替换apply，不修改SDPA、KV动态cat、MLP、Linear、生成、权重或精度。
元数据只有未跟踪checkpoints入口，没有已跟踪运行时改动。
Benchmark保存的权重SHA为545f4d3e0072c0f422c90e221100d0ebe756989d0f09af3ede57736680adb9e2，
与题目记录一致；环境和具体输入文件清单保留在用户结果目录。

最初浮点负号在目标LLVM生成fsub，被严格门槛阻止；后续改为FP32 bitcast→
uint32 XOR lane符号掩码→bitcast，不改两乘一加和禁用FP fusion/flush/reorder的选项。

## 单独张量和编译产物

证据：`data/data/rope-fp32-fused/sign-xor.rkEy7N`。

- 41组真实DCU张量全部bitwise_equal，max_abs/max_rel=0，signed-zero mismatch=0。
- 包含+0/-0、次正规、4对FMA敏感消去和四个边界case内各256个有限值配对；
  另有32条lane的CPU原始符号路径检查。后者不是HIP原始中间量检查。
- 37份编译产物静态门槛通过，185个产物文件哈希离线核验一致。
  LLVM合计74条fmul、37条fadd、0条fsub、0条fneg；汇编可见v_xor_b32，
  无门槛拒绝的FP32 FMA/MAD/sub及relaxed flags。不是形式化等价证明。
- 不宣称NaN payload覆盖；不把单独张量逐位一致扩展为完整模型logits逐位一致。

## 完整生成和logits

证据：`data/data/full-precision.PJhwWG`。两组保存capture重算报告均通过。
基线自比较和融合对照各4608/4608，reference对公开参考也全相同，首分歧均为空。
下表误差是reference自由历史与candidate共享历史的全词表logits误差。

| 负载 | 融合Token | 自比较max abs | 融合max abs | 融合max rel |
|---|---:|---:|---:|---:|
| B1/L32/G256 | 256/256 | 7.62939e-5 | 6.10352e-5 | 4.90075e-7 |
| B8/L32/G256 | 2048/2048 | 3.28064e-4 | 2.28882e-4 | 3.98336e-6 |
| B4/L32/G512 | 2048/2048 | 3.58582e-4 | 2.89917e-4 | 1.09280e-5 |
| B4/L512/G64 | 256/256 | 8.39233e-5 | 7.62939e-5 | 3.56843e-6 |

两组的共享历史logits逐位相等向量均为0/4608。自比较也有差异，不能直接归因到RoPE；
也不能据融合max abs低于这次自比较就断言融合对完整logits没有影响。
相对误差分母为max(abs(reference),1e-12)。

## 无Profiler完整Benchmark

证据：`data/data/benchmark.TXZNKC`。每负载warmup=3/repeat=5，第二轮反转入口顺序。
80次正式计时全部same=total、consistency_rate=1、exact_match=true。
下表每版本每负载合并10次；stdev包含轮间漂移，不是均值置信区间。
逐次时间、每轮mean/stdev/min/max/sum完整保存在results.json。

| 负载 | 原mean±stdev s | 融合mean±stdev s | 耗时下降 | 两轮分别下降 |
|---|---:|---:|---:|---:|
| B1/L32/G256 | 6.880732±0.020211 | 6.735238±0.029232 | 2.1145% | 2.6576% / 1.5689% |
| B8/L32/G256 | 6.886080±0.018957 | 6.761490±0.021027 | 1.8093% | 1.7895% / 1.8292% |
| B4/L32/G512 | 13.893293±0.032159 | 13.584733±0.031491 | 2.2209% | 2.1882% / 2.2537% |
| B4/L512/G64 | 1.821311±0.018235 | 1.765241±0.008878 | 3.0785% | 3.6689% / 2.4770% |

第一轮计时总和147.748883→144.355389秒；第二轮147.065280→144.111637秒。
两轮总计减少6.347136秒（2.1529%）；不挑单次最优值拼成绩。

## 主Trace：host/device时间

证据：`data/data/trace.thqPOM`。六组均c88d1da、B8/prefix32/8 Token，短窗口64/64。
六份launch-analysis均从原Trace重新计算，保存值逐项一致；Trace SHA匹配。
以下仅在同种配置内比较，单位ms；所有Kernel均在device0/stream0，另有一次H2D和一次D2H。
Trace未给拷贝字节数，不宣称传输字节已验证相同。

| 主对照指标 | 原版 | 融合 |
|---|---:|---:|
| 实际cat=kernel数 | 9361 | 7201 |
| 白名单host launch数 | 9361 | 7201 |
| host launch API累计范围墙钟 | 43.111 | 35.949 |
| Kernel累计Duration | 94.710 | 86.868 |
| Kernel+copy设备活动区间并集 | 94.735 | 86.893 |
| Trace contest_generate CPU窗口 | 365.312 | 331.226 |
| 窗口内未捕获设备活动的空档 | 270.577 | 244.333 |
| 带采集generate+结束同步 | 346.453 | 311.892 |
| 单次无采集短窗口对照 | 217.843 | 212.939 |

设备累计Duration不是设备墙钟；API范围不是纯CPU消耗；空档不是硬件利用率或可回收时间。
Trace窗口与工具的profiled_wall取点不同，不强行对齐二者。
主窗口带Profiler约9.98%的差异不是完整Benchmark收益；单次短窗口也不能替代两轮测试。

融合窗口新增1728次hipPointerGetAttribute，累计1.087ms；不能把未标注CPU范围全称为Python，
也不能只根据设备空档就宣称唯一瓶颈是host launch。

## 独立RoPE标注Trace

两个版本各432个CPU user_annotation rope.apply。
在同线程CPU范围中唯一定位launch runtime，再用唯一correlation连接设备Kernel；
不用设备时间区间给Kernel猜归属。原版还能经runtime External id唯一连接到ATen，
融合版432次launch没有唯一ATen前端链接，但明确落在CPU rope.apply内，关联到432个Kernel。
此为独立标注诊断，不改变正常模块归属算法，也不把缺失ATen链接伪装成恢复了原生父链。

| 带同样标注的指标 | 原版 | 融合 |
|---|---:|---:|
| 每apply实际Kernel | 6，全部432次 | 1，全部432次 |
| RoPE实际Kernel/launch | 2592 | 432 |
| RoPE Kernel累计Duration ms | 9.669274 | 1.102236 |
| RoPE launch API累计墙钟 ms | 11.412457 | 3.515132 |
| RoPE CPU范围累计墙钟 ms | 103.940762 | 65.971179 |

原版归属计数：neg432、stack内cat Kernel864、mul864、add432。
融合全部为hipModuleLaunchKernel，一次对应一个设备Kernel；不是用API次数冒充设备计数。
主Trace和标注Trace的总Kernel均各自9361→7201，非RoPE Kernel均为6769。
带标注device.csv包含自定义GPU标注范围，不能将其9795→7635当作计算Kernel数。
这些诊断内收益不直接换算为正常推理节省。

## 模块报表：热点观察与partial边界

两份check_profile_accounting.py均本地重跑passed，accounting只说明已捕获数据守恒。

| 归属指标 | 原版 | 融合 |
|---|---:|---:|
| 唯一活动（含拷贝） | 9363 | 7203 |
| 唯一CPU链接 | 8931（95.39%） | 6182（85.83%） |
| 模块归属 | 8904（95.10%） | 6157（85.48%） |
| 模块时长覆盖率 | 98.42% | 94.84% |
| missing / ambiguous / outside | 432 / 0 / 27 | 849 / 172 / 25 |

不猜测新增missing/ambiguous的原因，不人为补齐。
原生报表中已确认的Linear DCU Self为53.788*→52.667*ms，仍是已归属最大的类别。
Attention CPU Self为225.894→192.881ms（CPU模块范围墙钟，不是CPU忙碌时间）；
MLP CPU Self22.852→22.322ms，Linear CPU Self91.646→92.137ms。
不能把partial的Attention DCU Self差额当作精确RoPE收益，也不能把其他类别占比变化说成
它们绝对变慢。模块、内部算子、父子Total和grouped/detail之间不相加。

因此本轮验证了旋转与launch缩减、局部数值和完整Token一致，以及小幅完整负载收益；
剩余精确关键路径和所有设备活动的完整模块归属未证明，不作为已完成事实。

## 证据保存与复现

results.json含逐次Benchmark、两轮及合并统计、logits误差、六组Trace摘要、归属覆盖和
输入SHA256。原始PT/Trace/CSV/编译二进制留在上述data目录，不加入Git。
独立标注逐Kernel的本地复核表为`data/data/trace.thqPOM/review/*-rope-links.json`；
CPU范围关联方法见同目录analyze.py，不属于Profiler生产归属算法。
复现命令见SERVER_VALIDATION.md；此结果记录没有运行新推理或改动服务器工作区。
