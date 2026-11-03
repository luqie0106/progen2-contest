# FP32 Q/K Joint RoPE 独立实验

当前判定：**PERFORMANCE_CANDIDATE**。2026-11-01 用户完成会话复核并授权合入
`integration/fp32-optimized`，用于后续入口验收；不等同于入口验收已通过。

用户回传的本轮审计结论：80次完整测量，92,160/92,160 Token一致；四负载均值和下降
8.379%，两组配对全部更快，各负载均满足 max(B) < min(A)。RoPE实际提交432→216，
非RoPE设备活动计数不变；64组HIP位模式检查和192份编译算术检查通过。
生产形状VGPR保持9、未报告溢出，SGPR从24增至27。
完整模型logits不逐位一致，候选自身两次诊断也有差异，根因尚未隔离。
收益仅代表本次会话，不是固定跨环境收益。本次合并保留原`qkv_fp32_optimized`对照入口，
候选入口为`qk_joint_rope`，未修改公开Benchmark规则。

用户提供的外部审计记录（未随本次合并归档，也未在合并时重新审计）：
- `/Users/hualaiwu/Documents/Codex/2026-11-01/progen2-cpu-hip-hcu-dcu-bw/outputs/qk-joint-rope-session-947qblrg-audit.md`
- 同目录 `qk-joint-rope-session-947qblrg-audit.json`

以下实现、本地检查与采集流程保留实验建立时记录；其中“未运行/未测”和“不建议合并”
描述的是初始状态，以本节的后续复核结论为准。

## 基点与隔离

- 分支 `feat/qk-joint-rope`，基点 `integration/fp32-optimized@8a0d526b5f7ce49a30736d05c841aee093e30c01`。
- 该基点是 `11e27f8` 的证据归档后继，不改变已验证运行时。
- 对照A：原封不动的 `qkv_fp32_optimized`；候选B：`qk_joint_rope`。
- 保留grouped QKV、展开表缓存、Math SDPA、custom GELU、动态KV；不引入Flash、混合精度、Graph或额外优化。
- `PROGEN_QK_JOINT_ROPE=0` 可在新入口安装旧路径；默认1。正式配对用两个明确作品入口，避免环境变量混淆。

## 实现前源码与历史审查

审查基点中的 `attention_rope_layout/{core,kernel}.py`、`qkv_fp32_optimized/core.py`、
`rope_expanded/core.py`、`rope_cache/core.py`、`mlp_fusion/triton_gelu.py`、模型Attention forward，
以及 `docs/FP32_COMBINED_BASELINE.md`、`attention_rope_layout/INTEGRATION_ABBA.md`、
`docs/analysis/attention-rope-layout-{XQhZXH,qmV3Vn}/REPORT.md`。

旧full-head实现为 `4605031`；组合与验收沿 `ab3af74`、`a18923e`、`41d52a6` 等历史保留。
`rope_full_head_output` 是运行时metadata标志，并非另一个联合Q/K Kernel。
历史文档提过“Q/K联合RoPE”设计，未找到真正联合提交的已完成实现或实测。

现有forward依次执行 `key=apply_full_head(key,...)`、`query=apply_full_head(query,...)`。
原始旋转接口一次只接收一个张量，所以每层两次输出分配、参数准备和Kernel提交。
本候选只将这两句替换成 `query,key=apply_joint(query,key,sincos,offset)`。
已有AST漂移检查、grouped权重重排和head split均复用，其他forward代码保留。

### Q/K布局和表语义

生产QKV矩阵是 `[B,S,4608]`，按Q/V/K各1536分组。Q/K view为 `[B,S,16,96]`，
rotary_dim=48，尾部48元素不旋转。Q通常storage_offset=0，K=3072，指针已经指向view首元素。
Kernel不再次叠加storage offset，也不假设输入连续。

本地对真实view操作记录的典型stride：

|B/S|Q和K stride|Q/K storage offset|
|---|---|---|
|1/32、8/32|[147456,4608,96,1]|0 / 3072|
|1/1|[1536,1536,96,1]|0 / 3072|
|8/1|[4608,1536,96,1]|0 / 3072|
|4/512|[2359296,4608,96,1]|0 / 3072|

这些是CPU view结构验证，不冒充实测HIP布局。实际Attention输入由数值worker记录到layouts.json。
size=1的维度stride可折叠，必须传真实stride，不能硬编码sequence stride=4608。

Q/K同一层共享sin/cos和offset：prefill offset=0；decode offset是既有KV长度，
当前新sequence长度通常为1，cached chunk也保留offset+sequence语义。
sin/cos的row与rotary维分别传stride；支持非连续表和非零表storage offset。
OFFSET继续是runtime标量，不改成constexpr，不按每个Token编译一个版本。

独立Kernel额外覆盖不同Q/K head数和head宽度，只要求同B/S、同device、FP32、
rotary_dim相同且不超过各自head宽度。该兼容性不代表把生产模型改成GQA。

## 单一候选与内存设计

- K先、Q后，各自 `torch.empty`，与旧分配顺序一致；两个输出独立storage，不与任何输入/表别名。
- 两个输出均为原形状的连续张量、storage_offset=0，与旧full-head输出接口一致。
- 不预分配跨调用buffer，不改变下游输出所有权，不做contiguous或额外Copy。
- 固定二维grid：`(max(ceil(Nk/256),ceil(Nq/256)),2)`；第二维分别处理K/Q。
- region选择在CTA内一致；不同heads/width下，较小区域多余block由旧body的mask保护。
- 一次调用 `_qk_joint_rotary_kernel[grid]`；内部直接调用原 `_rotary_kernel` JIT函数体。
- 保留IEEE符号位XOR、两次独立FP32乘法再加法、未旋转尾部原位模式复制。
- 固定block=256、num_warps=4、num_stages=1、enable_fp_fusion=False、
  allow_flush_denorm=False、reorder_instr=0。没有autotune或多参数搜索。
- 编译器可能增加寄存器/参数压力；不能由源码断言实际Launch数、FMA缺失或速度收益。

## 已完成的本地验证

本地Torch 2.4.1 CPU，无HIP/Triton运行设备。

- 实际联合Kernel AST调用原算术body的64组CPU模拟通过；每组3次候选运行。
- 覆盖B1/B8、P32/P512、decode、多offset、表末端、连续/跨步/广播/permute、
  不同head数/宽度、full/partial rotation、非整block边界、signed zero、subnormal与FMA cancellation输入。
- 输出与原双提交body模拟逐元素int32位模式一致；尾部一致，输入storage不变、输出无别名。
- 8组小Attention边界CPU模拟通过，比较QKV、进入core的Q/K/V、Attention输出、投影及KV；
  包含prefill、两步decode和cached chunk。不是完整模型生成验收。
- 原 `tools/check_qkv_fp32_optimized.py` CPU检查通过。
- workflow的合成记录测试覆盖错误Token、额外Copy、缺失Launch、重复correlation、错误环境/负载等拒绝路径。

本地原始结果位于独立worktree的 `data/qk-joint-rope/local-final/result.json`，不纳入Git。
失败会保留输入完整backing storage、shape/stride/storage offset、表、offset、输出、误差及编译产物。
CPU通过不能升级为HIP位模式或性能通过。

## DCU单次固定流程

由用户在HIP服务器运行；本地代理不连接服务器，不执行DCU。
在该独立分支、源码干净且设备空闲时：

```bash
python tools/run_qk_joint_rope.py
```

脚本只用新建的session目录，不选latest、不自动重试、不清理旧结果。它依次执行：

1. 同进程记录Git/source/model/tokenizer哈希、Torch/HIP、设备、环境和进程快照。
2. 独立64组HIP位模式及三次稳定性检查；旧Q/旧K/联合Kernel编译产物均经原算术门槛检查，
   保存资源字段n_regs/n_spills等；缺失字段记null，不推断occupancy。
3. A/B完整四负载公开参考及共享历史诊断，复用capture/build_reports；保存logits、Token、布局、首次差异。
   独立Kernel须bitwise；完整模型按Token门槛，logits差异单独记录，不擅改容差。
4. A/B分别采B1/B8、8步、无模块Hooks的原Profiler。确认旧432、新216次RoPE Kernel，
   每项唯一关联hipModuleLaunchKernel；非RoPE设备活动类别/符号/计数必须一致。
5. 数值与Launch门槛通过后，才运行固定四形状局部ABBA微基准：B1/B8 × Prefill32/Decode1。
   分别记录host enqueue、CPU秒、完成墙钟、GPU event span；event span含主机供给间隙。
6. 四负载完整无Profiler A1→B1→B2→A2，每负载warmup3/repeat5，复用原Benchmark计时与一致率。
   A/B相同的外层记录器只在内存保存generate输入/输出引用，文件在计时结束后写出。
   该记录层在计时内有少量相同的Python成本；不更改原Benchmark的同步/计时边界。
7. 离线复核输出 `review.json` 和 `REPORT.md`；包含逐次耗时、same/total、均值、stdev、CV、
   两个反序进程配对、Profiler Kernel累计时长、局部微基准，以及证据边界。

数值失败立即停止，不进入局部或完整性能阶段。任一阶段失败都保留原目录。
数据下载后可只运行 `python tools/review_qk_joint_rope.py /精确session目录` 复核，不重新推理。

## 判定与当前报告

|项目|当前证据|
|---|---|
|实际实现|本分支qk_joint_rope/{core,kernel,solution}.py；原对照文件未修改|
|历史重叠|有联合设计提议，无已完成联合实现；不重复单张量RoPE融合|
|独立Kernel|64组CPU源码模拟通过；HIP未运行|
|完整Token一致性|未运行；8组CPU Attention边界不是完整模型结果|
|实际Launch|未测；432→216是严格待验证目标|
|Kernel执行时间/寄存器变化|未测；不能以CPU模拟或event span代替|
|四负载无Profiler ABBA|未运行|
|建议合并|否；INCONCLUSIVE|

真实位模式/Token失败为NUMERICAL_FAILURE；完整测量整体不改善为NO_MEASURABLE_GAIN。
保守PERFORMANCE_CANDIDATE要求四负载两对均改善、且每负载全部B样本低于全部A样本；
有整体改善但样本重叠/方向不稳时保留INCONCLUSIVE，不把它等同于证明无收益。
两个进程配对不足以证明跨会话稳定性，所有判定均不自动merge。
