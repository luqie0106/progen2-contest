# Block-local MLP dispatch：完整 Token 数值验收

**最新结论：TOKEN_PASS。** `20261101-175606@8d883c7` 已完成真实DCU验收，A/C及各侧公开参考均4608/4608，实际全序列路由通过，本地离线复核通过。允许建议进入正式24场景Gate2；本轮没有执行Gate2/Benchmark/Profiler，详见[最终实测审查](20261101-175606/REVIEW.md)。下文未测和失败记录保留建立工具及前置检查阶段的历史状态。

当前结论：**INCONCLUSIVE（等待服务器实际执行与回传）**。本机Darwin arm64、无Torch/HIP/DCU，不伪造完整生成结果。已完成只读实现复核、验收工具和本地依赖无关测试；没有运行Gate2、Benchmark、Profiler或合并分支。

首次回传 `20261101-175013@b194704` 仅完成前置检查，因新增未跟踪归档 `native-api-20261101T094546Z.tar.gz` 停止；A/C尚未启动。判定INCONCLUSIVE、不允许Gate2，见[启动阻塞审查](20261101-175013/REVIEW.md)。已精确补充该路径，不改变计算候选；需新目录重跑。

第二次回传 `20261101-175301` 又因根目录的新数据归档在前置检查停止，仍未启动A/C。后续规则改为允许仓库根目录未跟踪的 `.tar.gz` 数据归档，避免独立实验回传包逐个触发阻塞；不读取这些归档，实际源码、输入、模型路径及前后身份检查保持不变。tracked改动、未知脚本和子目录文件仍拒绝。此规则取代历史归档名称逐个允许方式，历史报告保持原样，详见[本轮复核](20261101-175301/REVIEW.md)。

## 只读复核与候选追溯

- 开始时分支 `feat/mlp-block-dispatch`、HEAD `b2e0fac`，工作区干净。
- 数值候选仍为 `3c7075a5b47bc36589a976184143451ef9bb2f6c` 中的实现。本轮只新增独立验收工具及说明，不改 `mlp_block_dispatch/{core,solution}.py`、native.cpp、对照入口、原模型、baseline、public_test、Benchmark或历史原始归档。
- 已有局部包 `data/20261101-173124.raw-results.tar.gz`，SHA256 `953d12949f83a292687368a28f30bcec9e75a9f0428b20c7d1bc49d2fad8b072`，保持不变。该局部性能/数值证据仍适用于同一计算候选，不能替代完整Token验收。
- A入口为 `qk_joint_rope`；C入口为 `mlp_block_dispatch`。C继承A，只增加block-local MLP分派与固定六个solution，无其他优化变量。原MLP/Linear、GELU/dropout、FP32、动态KV、Math SDPA、grouped QKV、联合RoPE及原generate均保留。
- 运行前对计算相关目录和public_test、正式cases、Benchmark源码逐项比较冻结提交的Git blob；存在变化直接INCONCLUSIVE。完整运行HEAD与冻结计算实现身份分别保存，避免把新工具提交冒充旧实测HEAD。

## 输入、随机条件与比较口径

复用 `public_test_data/public_cases.json` 中的正式prefixes与参考输出，保存原文件字节及哈希，不另造输入，不使用warmup_prefixes代替正式输入。
每侧使用独立新进程；模型初始化及每次生成前均设置Python random、Torch CPU和CUDA种子20261101，PYTHONHASHSEED相同。原生成是限制20种氨基酸的greedy argmax，无采样；不启用新的确定性算法或修改数学策略。

两侧记录实际模型源码、config、权重/配置资产SHA256、tokenizer、参数schema/精度、Attention/generate/reset代码、运行metadata及Torch/HIP/设备/环境；数值接受前要求对应身份相同。TunableOp及搜索在启动前关闭，联合RoPE和grouped QKV明确开启。

|负载|生成位置数|A/C same/total（待实测）|
|---|---:|---|
|B1/P32/G256|256|NOT_RUN|
|B8/P32/G256|2048|NOT_RUN|
|B4/P32/G512|2048|NOT_RUN|
|B4/P512/G64|256|NOT_RUN|
|全局|4608|NOT_RUN|

每侧先无观察器运行完整四负载，不记性能成绩。使用原validate_prefixes/validate_outputs检查输入及完整输出。原generate每个Token映射为单个canonical字母，保存原输出字符串，并通过同一个tokenizer的canonical字母↔ID一一映射恢复对应实际输出Token ID；不对整串重新进行可能不同的BPE分词。
对A/C全序列逐样本逐位置比较Token ID，同时核对各侧与公开参考。保存全部差异及首个差异的load、零起始sample/position、字母与ID、原prefix和完整生成参数。长度缺失绝不按zip截断后宣称通过。

## 单独的全序列路由核查

每侧另外运行同样四负载完整生成：block prehook观察真实layer_past，原Linear prehook记录ATen入口；C临时观察绑定的实际LinearPlan.forward方法，使用原decode代码对象、其余原闭包、原参数，调用原native方法，不改算术、solution或输出。所有观察器在结束后恢复。
数值主输出不带上述观察器；观察输出还必须逐Token等于本侧无观察器输出，否则INCONCLUSIVE并保留差异，不用观察器改变后的结果掩盖主输出。

每负载、每层要求prefill的fc_in/fc_out各一次ATen；decode各G−1次：A全部ATen、C全部native。完整检查27层及实际M，不以installer标志或预测Counter代替入口记录。C意外走ATen、漏层、重复或未知入口均不允许TOKEN_PASS。该入口核查不是设备kernel trace，不宣称rocBLAS内部调度已被Profiler证明。

## 产物与判定

入口 `tools/run_mlp_dispatch_tokens.py`；worker为 `tools/mlp_dispatch_token_worker.py`；只读复核 `tools/review_mlp_dispatch_tokens.py`。

新建精确session目录，保存：前后identity、implementation冻结对照、原cases、配置、A/C进程命令和完整stdout/stderr日志、各侧前后环境、runtime、原输出及Token ID、encoded prefixes、全序列路由与观察输出、report/status、所有文件SHA256。失败也保存部分文件，不重试、不选latest、不改旧包。

- **TOKEN_PASS**：四负载A/C 4608/4608、公开参考对照完整、身份和路由证据完整，允许建议进入正式24场景Gate2；本脚本不启动Gate2。
- **TOKEN_FAILURE**：已保存A/C Token差异，即暂停性能晋级；不放宽容差、不搜索solution、不启动性能测试。
- **INCONCLUSIVE**：运行环境、身份、完整性、路由或观察重复性不足；不能宣称通过。

本地 `tools/check_mlp_dispatch_tokens.py` 使用明确标为合成的数据测试末位差异定位、截断拒绝、回退/漏层拒绝、完整证据判定、证据缺失与哈希/身份变化；不运行模型、不产生模拟性能。此前block结构测试也通过。硬件结果须回传后另存实测审查，本文件不预填Token通过。

## 服务器运行

提交推送后执行，拉取或本地检查失败先停止，不reset/stash/清理已有文件。本轮只做完整Token数值与独立路由核查，不调用public_test的计时main、Benchmark、Profiler或Gate2。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin feat/mlp-block-dispatch
git log -1 --format='%H %s'
ls -lh tools/run_mlp_dispatch_tokens.py tools/mlp_dispatch_token_worker.py \
  tools/review_mlp_dispatch_tokens.py tools/check_mlp_dispatch_tokens.py
python tools/check_mlp_dispatch_tokens.py
python tools/check_mlp_block_dispatch.py
git diff --check

RUN="results/mlp-dispatch-tokens/$(date +%Y%m%d-%H%M%S)"
echo "$RUN"
# 启动器为A/C两个子进程明确设置关闭TunableOp/搜索和相同种子。
python tools/run_mlp_dispatch_tokens.py --out "$RUN"
# 无论判定是否通过均保留、复核、打包本轮证据，不启动后续性能阶段。
python tools/review_mlp_dispatch_tokens.py "$RUN" > "$RUN.offline-review.json"
cat "$RUN/status.json"
tar -czf "${RUN}.raw-results.tar.gz" "$RUN" "$RUN.offline-review.json"
sha256sum "${RUN}.raw-results.tar.gz"
echo "结果包：${RUN}.raw-results.tar.gz"
```

A/C完整日志分别为 `$RUN/A.log`、`$RUN/C.log`。主比对在 `$RUN/report.json`，worker失败另有各侧status与failure.json。压缩包SHA256在打包后由外部命令记录，不能将包含自身的包哈希写回包内。本地离线复核同一精确session，不执行推理。
