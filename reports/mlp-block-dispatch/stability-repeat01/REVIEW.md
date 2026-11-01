# Block-local MLP dispatch：预注册独立复测 R1 审查

2026-11-01。**ORIGINAL_GATE2=GATE2_FAILURE；REPEAT_GATE2=GATE2_PASS。**

新轮 24/24 案例、48/48 scope 满足原门槛。原始包、源码、环境、路由、数值与全部计时经本地完整复核，结果与服务器原检查器完全一致。本轮没有调整候选、样本量、门槛、统计或过滤规则，没有补采或择优窗口。

独立复核后，**接受 R1 作为该冻结候选的新轮 Gate2 通过证据，可以准备单独预注册的完整模型 ABBA**。原轮失败不撤销，两轮整体判定不一致，不宣称“跨会话稳定 Gate2 全通过”。现有 decode 局部收益在两轮均通过原 stable_positive，值得继续保留；完整模型收益仍未测。本轮不自动重跑 Gate2、不启动 ABBA/Benchmark/Profiler、不合并 integration/main。

## 身份与完整性

|项目|核查结果|
|---|---|
|新包|`data/stability-repeat01.raw-results.tar.gz`，约 120 MiB，原样保留|
|新包 SHA256|`9eddca3cd9355e438695fffa486c6a9f0f01d31857d16c9da174c91dd54695b0`（本地计算，未另收到用户校验值）|
|新会话|`results/mlp-dispatch-gate2/stability-repeat01`|
|新轮运行 HEAD|`c4673e1ccfad4eb8ea06f3c0bcd1042ae9a7940b`，与交付冻结 HEAD 一致|
|分支|`feat/mlp-block-dispatch`；前后 identity 完全相同|
|源码|205 项源码记录逐项对应新轮运行 HEAD 的 Git blob；复算 helper 与记录哈希一致|
|计算候选|仍冻结于 `3c7075a5b47bc36589a976184143451ef9bb2f6c`，implementation 及计算路径记录与旧轮相同|
|证据|两轮各自完整 manifest 的 48 文件均通过，包括真实输入 tensor 和完整 Token 前置目录|
|覆盖|新轮 24 案例、48 scope、1536 leg，48 scope 连续完整、原 A/B/B/A 顺序和配对统计通过|
|局部数值|384/384 finite/tolerance 比较通过；不等同新增完整模型 logits/Token 逐 bit 验收|
|前置 Token|重新复核原完整 TOKEN_PASS：A/C 及公开参考均 4608/4608；不是本轮重新生成完整序列|
|运行状态|MEASURED；无失败 scope；完整进程日志存在且正常结束|

工作区仅有已允许的根目录未跟踪数据归档，其中新轮比旧轮多两个 m8 数据包；不影响源码身份，未自动删除或掩盖这些条目。完整记录在 `audit.json`。

旧包 SHA256 仍为 `6c3c424360feed8da47dc46bd6710ef148fcfa6cd59ef290cbbb1591476dc84b`；旧轮 `6e64094` 的 204 项源码同样逐项重新核验，原 GATE2_FAILURE 完整复现。

## 环境与协议可比性

两轮保存的 `environment-before.json`、`environment-after.json` **内容完全相同**；各轮运行前后也相同。Python 3.10.16、Torch 2.4.1、HIP 6.1.25065、BW/gfx936、FP32、TF32=false、matmul=highest，TunableOp enabled=false/tuning=false，动态库路径/哈希、DTK、线程及其他已记录环境项均匹配。

`native-runtime`、`model-runtime`、`config`、`implementation`、`installation`、`routes`、`capture`、`capture-outputs`、`token-prerequisite-review` 的 JSON 内容也逐项相同。相同 seed、模型资产及捕获元数据/短输出不等于已经逐元素重新加载比较两个 `block-inputs.pt`；本次仅验证其各自 manifest 哈希，没有宣称跨会话 tensor 序列化或实际值逐 bit 相同。

复测使用原每侧 5 次 warmup、8 块 ABBA、每 leg 16 次调用、原 3000 次块 bootstrap；prefill 均值回退不超过 1%，decode 必须原 stable_positive。原 checker 对两轮全部 scope 原始数据分别复算，并校验原报告与状态；没有跨轮合并样本或平均后重判。

保存环境一致不证明运行过程中调度、外部负载、时钟、缓存或温度一致；这些状态仍未记录。原固定 ABBA 的位置混杂限制仍然存在。

## 两轮门槛及局部收益

|阶段 / scope|R0|R1|
|---|---|---|
|完整 Block decode|12/12；改善 2.852802%～3.262725%|12/12；改善 3.122147%～3.360627%|
|隔离 MLP decode|12/12；改善 21.656475%～23.007705%|12/12；改善 21.431931%～22.414408%|
|完整 Block prefill|12/12；最大回退 0.193753%|12/12；最大回退 0.274730%|
|隔离 MLP prefill|11/12；最大回退 1.020128%|12/12；最大回退 0.439195%|
|整体|23/24 案例，47/48 scope，FAILURE|24/24 案例，48/48 scope，PASS|

R1 完整 Block decode 各负载逐层改善：

|负载|改善范围|
|---|---:|
|B1/P32/G256|3.302696%～3.360627%|
|B8/P32/G256|3.122147%～3.206773%|
|B4/P32/G512|3.156406%～3.246593%|
|B4/P512/G64|3.219194%～3.319821%|

新轮 prefill 的最差项已改变：Block 为 load3 第 26 层；隔离 MLP 为 load2 第 0 层。没有仅重跑旧失败项，所有 48 scope 的新旧均值、收益与布尔判定并列保存在 `comparisons.csv` 和 `audit.json`。局部墙钟收益不能外推完整 generate 加速，也不能将 scope 相减推算分派开销。

## 原唯一失败项的两轮对照

`load3_b4_l32_g512:13:prefill / mlp_bound`，M128。

|指标|R0|R1|
|---|---:|---:|
|A 均值 μs|331.999914|340.568086|
|C 均值 μs|335.386738|341.757816|
|C−A μs|+3.386824|+1.189730|
|均值回退|1.020128%|0.349337%|
|A/C CV|1.622786% / 1.584036%|1.429571% / 1.626412%|
|节省量 A−C 的原 95% CI μs|[-7.324109,+0.572252]|[-4.463069,+2.327862]|
|原 8-MAD 标记|均无|均无|
|原 prefill 判定|FAIL|PASS|

两轮 CI 均跨零；R1 PASS 的依据是其原均值门槛，**不是 CI 跨零**。同理 R0 依然失败。R1 中该项仍有正回退，不宣称其绝对开销为零。

以下为 **POST-HOC DIAGNOSTIC**，只用于解释稳定性：

- R1 前四块回退 -0.013799%，后四块 +0.716534%；旧轮前后为 +0.018785% / +2.037131%。新轮仍有前后差异，但幅度不同。
- R1 的 C−A 块差标准差 5.213254 μs、6/8 块回退，原样保留。R1 A-first 相邻差 +6.727672 μs，C-first 为 -4.348211 μs；旧轮分别 +3.662789 / +3.110859 μs。新旧条件统计不同，未识别确定因果。
- R1 host_enqueue 均值差 -0.000359 μs，wall−enqueue 差 +1.190090 μs；差主要在尾部完成等待残差。该残差不是 device event 或 kernel 时间，不能据此归因为 native GEMM。

这次独立重复说明原失败的数值没有原样复现，并加强了“测量条件会影响边界判定”的推断；**并未证明 R0 是随机噪声或其判定错误**。Prefill 的隔离 MLP 两侧仍执行同原 forward，没有执行 native 或阶段选择。

## 独立决策与下一步

原审查结论 REPEAT_JUSTIFIED 保留；其预注册的唯一一次完整复测已经执行并复核，不追加 Gate2 重跑。

接受 R1 的理由是冻结 HEAD、原始协议、全部场景、全部门槛与前置数值条件都得到完整可复算证据支持，且未发现环境/源码漂移或选择性保留。两轮 decode 全覆盖正向，值得进入下一阶段的实际模型验证准备。接受 R1 作为新轮证据并不撤销 R0，也不声称跨会话整体全部稳定通过。

下一步可准备单独冻结的完整模型 A/C ABBA：保持四公开负载、计时及一致率规则，记录完整输出/Token、实际路由和环境，评估端到端收益。这需要独立方案与执行，不在本次回传审查中启动；不以局部收益预填完整成绩，不自动合并。当前候选已是 native 仅接 decode、prefill 原 MLP，无需为通过而改算术或删除 prefill 验收。

## 文件与复现

- `tools/review_mlp_gate2_repeat.py`：只读解开两个固定 SHA 原包，分别复用原检查器、核对 Git blob/前后身份/完整环境、比较全部 scope。
- `audit.json`：机器结果、两轮原检查器结论、全部 scope 比较、旧失败项诊断及独立决策。
- `comparisons.csv`：48 scope 的两轮原均值、原通过状态及局部收益。
- `raw/`：新包顶层 JSON/JSONL（不重复保存固定的 cases.json）、完整进程日志与服务器离线复核的原字节副本。**不含大 block-inputs.pt 或重复 Token 前置目录；原 manifest 指向完整原包，不能对这个子集声称完整 manifest 通过。** cases.json 的原字节及其余完整证据永久保留在 data 原包。

```bash
cd /Users/hualaiwu/Documents/progen2_contest
python3 tools/review_mlp_gate2_repeat.py \
  --original data/20261101-181601.raw-results.tar.gz \
  --repeat data/stability-repeat01.raw-results.tar.gz \
  --out /private/tmp/mlp-gate2-repeat-independent-review
git diff --check
```

输出目录必须是新的，脚本拒绝覆盖已有结果。本机完整原检查器和新旧比较均成功；数据由服务器真实 DCU 采集，本地只做离线复核，未新增硬件实验。
