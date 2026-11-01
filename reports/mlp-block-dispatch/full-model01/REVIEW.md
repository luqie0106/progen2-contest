# Block-local MLP dispatch：完整模型 ABBA 实测审查

2026-11-01。结论：**PERFORMANCE_CANDIDATE**，保留当前仅 decode 使用 native MLP 的候选。

完整 A1→C1→C2→A2 四进程 ABBA 已完成并通过本地只读独立复核。四负载均满足事先冻结的保守条件：两对进程均改善，且每负载全部 C 正式样本低于全部 A 正式样本。四负载均值和由 **23.342899 s** 降至 **22.785131 s**，本轮耗时减少 **2.389456%**。

这是相对 **qk_joint_rope 控制入口**的完整生成收益，不是相对 baseline 的全部优化幅度，也不是官方竞赛成绩。只有一组 ABBA、每侧两个独立进程，不宣称跨会话稳定。未运行 Profiler，未合并 integration/main，不自动追加测试。

## 身份、前置与完整性

|项目|核查结果|
|---|---|
|原包|`data/full-model01.raw-results.tar.gz`，126217074 bytes；原样保留|
|SHA256|`cefcfe30db1e196ae8af39500fcc9fc5dcc37ee1aef9a9c78367078069430715`，本地计算；未另收到用户校验值|
|会话|`results/mlp-dispatch-abba/full-model01`|
|运行 HEAD / 分支|`f4c29c5eb105757cab7aa4517f520af90057d7bb` / `feat/mlp-block-dispatch`|
|冻结计算候选|`3c7075a5b47bc36589a976184143451ef9bb2f6c`，未改变算术、phase dispatch 或 native solution|
|源码|211 项源码记录逐项对应运行 HEAD 的 Git blob，前后 identity 相同；复算 helper 字节与记录一致|
|证据|完整根 manifest 102 文件核对通过；内嵌 R1 Gate2 的 48 文件与完整 Token 前置再次通过原 checker|
|执行|4 个不同 PID 的独立新进程，顺序 A1/C1/C2/A2，时间不重叠，均退出 0|
|样本|四负载各进程 warmup=3、repeat=5；48 次完整预热、80 次正式调用，无缺测或补采|
|原报告复算|本地与 runner/server 离线报告判定、原始时间、均值、覆盖及布尔状态一致；6 个 stdev/CV 字段存在约 1e-17 末位舍入差，沿用原 `review_mlp_block_dispatch.equal` 容差核对，不修改门槛|

运行窗口为北京时间约 19:31:57～19:46:01。进程分别为 A1=10041、C1=10121、C2=10172、A2=10223。每进程只有一个本轮 Benchmark result，不使用 latest 或其他旧目录。

各进程前后环境 JSON 与接受 Gate2 的对应环境完全一致：Python3.10.16、Torch2.4.1、HIP6.1.25065、BW/gfx936、FP32、TF32=false、matmul=highest、TunableOp enabled=false/tuning=false、同 BLAS/DTK/动态库哈希及已记录线程/环境设置。A/C 各自模型配置、资产、tokenizer、encoded inputs、参数 schema、Attention/Block/generate/reset 代码和元数据均对应前置 Token 接受身份。

A 无 native 计划；C1/C2 均验证 27 层、54 个真正绑定的 LinearPlan.forward 与同一 native 库。完整计时调用中没有插入路由 hook；全序列入口计数仍是历史 Token 前置证据，不冒充新一轮计时内观测。

## 完整输出与 Token 一致性

- 80 次正式调用逐条验证格式和完整长度，全部原始字符串及 canonical Token ID 保存。与公开参考 **92160/92160**，一致率 100%。
- 对应迭代的 A1/C1、A2/C2 再逐样本逐位置比较：**46080/46080**，无首差。
- 两种总数是不同比较口径，不能相加作为独立数值证据；不能解释为 logits/中间 tensor 逐 bit 相同。
- 参考与 warmup 校验记录也完整保留，但 warmup 使用不同 prefixes，不与正式参考比一致率。

原 Benchmark 的计时、reset、同步及一致率算法保持不变。generate 没有加包装或观察器；输出归档发生在计时结束后的 validate_outputs 中。归档 I/O 可能影响调用之间的条件，不能解释为完全无扰动的连续执行；原计时并不包含这些落盘操作、模型加载或进程总耗时。

## 事先冻结的完整模型性能判定

每负载 A/C 均为对应两进程共 10 次正式时间的均值。统计直接复用原数据，没有删除离群值、选最优窗口、改变配对或跨轮混合。相对收益为 `1−C_mean/A_mean`。

|负载|A 均值 s|C 均值 s|耗时减少|第一对 C1−A1 s|第二对 C2−A2 s|
|---|---:|---:|---:|---:|---:|
|B1/P32/G256|5.424685|5.328978|1.764277%|-0.129785|-0.061628|
|B8/P32/G256|5.480463|5.330484|2.736610%|-0.156666|-0.143292|
|B4/P32/G512|11.009469|10.752633|2.332870%|-0.190971|-0.322702|
|B4/P512/G64|1.428282|1.373035|3.868021%|-0.056222|-0.054271|
|四负载均值和|23.342899|22.785131|**2.389456%**|—|—|

四负载都满足 max(C)<min(A)，且两项配对差均小于零，符合原完整模型保守规则，故为 PERFORMANCE_CANDIDATE。聚合是四负载均值之和，不是 token 加权吞吐，不能当作独立第五个负载。原局部 Block/MLP 收益没有代入或替代本轮完整时间。

## POST-HOC DIAGNOSTIC：离散度与进程漂移

以下仅补充解释，不替换原判定。CV 为每侧两进程合并 10 次时间的样本 CV，包含进程间差异。

|负载|A/C CV|第一对改善|第二对改善|min(A)−max(C) s|
|---|---|---:|---:|---:|
|B1/P32/G256|0.386957% / 0.465814%|2.384246%|1.140002%|0.043946|
|B8/P32/G256|1.258496% / 1.157949%|2.825117%|2.645979%|0.005704|
|B4/P32/G512|0.402635% / 1.040426%|1.728341%|2.941798%|0.086491|
|B4/P512/G64|0.330649% / 0.605040%|3.925588%|3.810139%|0.029455|

存在可见的进程均值漂移。例如 B8 的 A2 比 A1 快 2.344593%，C2 比 C1 快 2.164570%；B4/P32 的 C2 比 C1 快 1.948278%。不能用同设备/配置相同就排除时间环境变化。B8 的极值分离仅约 5.7 ms，说明该项虽通过原门槛，样本间余量不大。

两对方向均正和全样本分离支持本轮收益，但只有两对进程，不用 80 次调用伪造 80 个独立环境试验或统计置信区间。固定 ABBA 只能抵消部分线性漂移；缓存、频率、调度、外部负载等具体贡献没有被分别识别。进程列表保存在完整原包，不证明设备独占。

B4/P512/G64 的收益最大并不能证明 prefill 优化有效：native 仍只在 decode 执行，本轮计时包含整个 generate，没有将 prefill/decode 分段测量，不能直接分摊收益。

## 历史失败、保留决定与下一步边界

**ORIGINAL_GATE2=GATE2_FAILURE**、**REPEAT_GATE2=GATE2_PASS** 均永久保留。本轮完整模型性能候选不是撤销原失败，也不把两个 Gate2 结果改写成跨会话整体稳定通过。

当前仅 decode native MLP 已有历史完整 Token、独立完整 Gate2 新轮通过，以及本轮完整模型收益和 Token 对照，值得保留。可进入集成评审；本次只提交审查与归档，不自动合并 integration/main、不修改 prefill 或再搜索 solution、不自动运行下一组 ABBA/Profiler。若后续组合其他特性，须在 `exp/<组合名称>` 中保留真实 merge 历史，并对实际组合重新验收，不能将本轮结果直接贴给不同入口或环境。

## 文件、原始包与复现

- `audit.json`：源码/原包/前置身份、完整原检查器结果和 POST-HOC DIAGNOSTIC。
- `recomputed-report.json`：本地原只读 checker 完整复算；`loads.csv` 为四负载汇总，`timings.csv` 为全部 80 次原时间、PID、UTC 边界及一致数。
- `raw/`：本轮顶层及四 worker 的 JSON/JSONL/日志原字节副本，包含完整 validated outputs 和每进程唯一原 Benchmark result。**不是完整原包**：不重复保存 cases.json、Gate2/Token 前置目录或进程快照 txt；原 manifest 指向完整原包，不能对这个子集声称完整 manifest 通过。全部原件仍在 data 原包。
- `tools/archive_mlp_dispatch_abba.py`：固定本轮原包 SHA，只读复核、核对 211 Git blob、生成派生文件与原字节副本；拒绝复用输出目录，不执行模型。

```bash
cd /Users/hualaiwu/Documents/progen2_contest
python3 tools/archive_mlp_dispatch_abba.py \
  data/full-model01.raw-results.tar.gz \
  --out /private/tmp/mlp-full-model01-independent-review
git diff --check
```

上述输出目录必须是新的。本轮已有真实 DCU 采集；本地完成的是原始证据完整性及离线复算，不新增硬件推理。原包前后 SHA 未变，新增脚本的身份随机器审查文件保存。
