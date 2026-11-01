# Block-local MLP dispatch — 实现与独立诊断

最新完整模型状态：`full-model01@f4c29c5` **PERFORMANCE_CANDIDATE**，真实DCU四进程ABBA与本地完整复核完成。四负载均满足原保守规则，均值和耗时减少 **2.389456%**；80次正式输出与公开参考92160/92160，A/C配对46080/46080。相对入口为qk_joint_rope；只保留本轮证据，不宣称跨会话稳定，不自动合并。详见[完整模型实测审查](full-model01/REVIEW.md)；[FULL_MODEL_ABBA.md](FULL_MODEL_ABBA.md)保留原冻结协议。

当前状态：预注册独立复测 `stability-repeat01@c4673e1` **GATE2_PASS**，24/24案例、48/48scope通过，原检查器本地完整复核通过。完整Block decode改善3.122%～3.361%，隔离MLP改善21.432%～22.414%。独立复核接受R1作为新轮Gate2证据，可准备完整模型ABBA，尚未运行。原轮 `20261101-181601@6e64094` 的 **GATE2_FAILURE** 永久保留；不宣称跨会话整体稳定通过，不自动重跑或合并。详见[两轮对照审查](stability-repeat01/REVIEW.md)。以下为历史记录。

完整Token最新状态：`20261101-175606@8d883c7` **TOKEN_PASS**，A/C与公开参考均4608/4608，全序列prefill/decode实际路由核查通过。建议进入正式24场景Gate2，但尚未执行；未合并，未测完整Benchmark。详见[Token验收报告](20261101-175606/REVIEW.md)。以下早期未测描述保留历史上下文。

用户已批准Gate2，独立24案例、两scope的固定门槛及服务器步骤见 [GATE2.md](GATE2.md)。已新增工具，真实DCU运行与最终Gate2判定仍待回传；不自动运行完整模型ABBA。

最新状态：`20261101-173124@3c7075a`真实DCU诊断已完成，原离线检查通过。12个decode完整block案例改善3.09%～3.39%；M32 prefill回退0.007%～0.064%，未出现旧约20%回退。判为局部性能候选；完整候选Token、正式Gate2、完整Benchmark仍NOT_RUN。详见[实测审查](20261101-173124/REVIEW.md)。下文初始未测描述保留实现建立时的历史边界。

完整Token验收工具及执行步骤见 [TOKEN_ACCEPTANCE.md](TOKEN_ACCEPTANCE.md)。仅新增验收工具，计算候选未变；尚待服务器运行回传，当前Token判定INCONCLUSIVE。

2026-11-01。实现与本地结构验证完成；真实 DCU 数值、路由、性能均 **NOT_RUN**。
完整候选 Token、正式 Gate2、完整 Benchmark/ABBA、Profiler 均 **NOT_RUN**。
本轮不运行对 baseline 的完整对比，按用户安排留到明天。

## 身份与范围

- 独立分支 `feat/mlp-block-dispatch`，从 routing 审查 `bb0d884` 创建。
- A=`qk_joint_rope`；B=同一模型加 block 分派、decode 仍走原 ATen Linear；C=相同分派、decode 走 native。
- grouped QKV、Q/K joint RoPE 已在起点历史内；不在本轮重新合并特性。joint RoPE 既有正向会话记录不能作为新 MLP 候选的验收。
- 新作品入口 `mlp_block_dispatch` 继承 joint-QK；旧作品、原 installer/native.cpp、baseline/public_test/Benchmark/Profiler 不修改。
- 保留固定 M=1/4/8 的六个 solution，不再搜索。没有新增 C++ kernel、融合、预分配或 Graph。

## 最终调用路径

在安装阶段检查真实 block/MLP forward 与仓库上游 AST 一致，然后仅替换 block 内的既有 MLP 调用语句。
forward 签名、LayerNorm、Attention、residual、cache/attention 返回逻辑均保留。

- Prefill：`block.forward → 原 mlp → 原 Linear/act/Linear/dropout`。`layer_past is None` 时只做一次短路分支，不进新的 Python helper/外层 wrapper，不替换 MLP/Linear，也不执行 decode 布局检查。
- Decode：真实非空 layer_past + `[B,1,1536]` + B=1/4/8、同设备 FP32 连续 LN 输出时，直接调用安装时绑定的 `fc_in.plan.forward → 原 act → fc_out.plan.forward → 原 dropout`。
- 未支持的 decode、空 past、cached chunk、dtype/device/layout 不匹配：原 MLP 路径。此分派是明确设计的支持边界；native 执行异常直接传播，绝不捕获后重跑 ATen。
- 无 ContextVar、signature.bind、逐 Linear wrapper、route helper、Counter。保留 native.forward 的 validate、M map、execute.validate，以及原 allocation/bias/stream 行为。这不是之前已经回退的 C_run 替换。
- 阶段选择位于 block 的实际 MLP 调用处，复用当前层 layer_past，不在每个 Linear 重复识别阶段。不修改共享状态，不切换 MLP.forward，不影响后续请求。

Prefill 仍有一条 block 内分支，不能称零开销。M32 fallback 的历史损失与 decode 包装损失分别重测，不预设相同根因或已同时消失。
原模块对象保留，但 native decode 绕过 MLP/Linear Module.__call__，所以这些对象的 forward hook 不会观察 native 调用；本轮不修改模块归属规则，也不采集 Profiler。
只支持安装时的 eval/inference 模型与固定参数；安装后替换参数/激活、训练、编译组合与任意外部模块 hooks 不在本实验契约内。

## 硬件诊断设计

`tools/run_mlp_block_dispatch.py` 在真实 joint-QK 模型四负载各生成两步，保存全27层输入元数据、0/13/26层的24个真实 block 输入及 past/kwargs。捕获输入为控制路径，不是候选完整 Token 验收。
CPU/GPU恢复保留 shape/stride，独立 backing storage、offset可能不同；不声称原始存储别名重放。保存模型源码/配置/资产哈希和运行环境。

A/B/C 使用共享参数、同一输入，安装54个 native plan，不创建重复的多组 handle。计时外检查原 Linear 和预绑定入口；入口观察不等于 rocBLAS kernel trace。
所有24案例、两种 scope、三组局部数值和返回树检查先全部通过，再做计时：

1. `block`：真实完整 block，含 LayerNorm/Attention、阶段分派、MLP、residual、返回 KV；直接评价新分派整体成本。
2. `mlp_bound`：统一的实际 LN 输出，仅调用原 MLP 或预绑定 MLP；decode 路径选择在计时外。它隔离执行体，是不含阶段选择成本的诊断，不能当作生产 block 成绩。

每组8次预热；12个随机正反 block，每 leg16调用。墙钟含同步/输出生命周期；host_enqueue 不是纯CPU时间。保留3456条leg与原始统计，不删离群值。
prefill/decode 分开报告，每个M与层分别看 A→B、B→C、A→C 的配对均值与95% block bootstrap CI。两个scope不能相加或作严格成本拆分。
本流程为新候选局部诊断，不是正式晋级 Gate2。若有稳定净收益，后续另做新完整Token、正式24场景Gate2，再决定完整ABBA；不继承旧候选通过记录。

## 本地验证

`python3 tools/check_mlp_block_dispatch.py` 执行从真实上游提取的 MLP/block forward 与改写后的 block，使用假的算子验证路径和返回契约，不生成模拟性能数值。
覆盖：M32 prefill、S1 prefill、空past、M1/4/8 decode、cached chunk、unsupported batch/layout/dtype、位置/关键字参数、cache返回、dropout顺序、原模块身份、连续decode→prefill、源码漂移/重复安装拒绝、native异常传播。
本机无Torch/HIP；这些检查不能代表DCU数值或性能验收。

## 服务器交付

用户已授权提交并推送本分支；服务器执行前须成功拉取并确认提交身份。今天不要求执行完整 baseline 对比。禁止 reset/stash/强制覆盖处理切分支或pull失败。

### 首次启动阻塞修正

用户回传确认运行在 `feat/mlp-block-dispatch@c647d35`，没有 tracked diff，但存在10项未跟踪条目，因此旧的全工作区非空即拒绝条件提前阻塞；没有执行DCU。后续离线检查的 Incomplete hardware experiment 是同一次未采集的结果，不是另一次硬件失败。
现在仅允许本次明确回传的10个精确路径：`checkpoints`、`fixed-attention-results.tar.gz`、`fixed-mlp-results.tar.gz`、`low-precision-evidence.tar.gz`、`precision-boundary-results.tar.gz`、`precision-point-results.tar.gz`、`precision-review-results.tar.gz`、`reports/._fp32_integration_current_state.md`、`tools/probe_hip_graph.py`、`tunableop_results0.csv`。不删除、不移动、不加载这些归档或探针，不使用通配符放行其他脚本/目录。模型仍从既有指定资产路径加载并记录实际源码与权重哈希；不以允许 checkpoints 条目替代模型身份检查。
tracked 改动、其他未知条目或错误分支仍报错并列出具体原因。保存完整运行前 identity 与运行后 identity-after；分支、HEAD、工作区条目和 tracked 源码哈希必须前后一致，离线检查使用相同规则。本修正只调整前置状态校验，不更改模型、计时或数值门槛。
旧失败目录保留；拉取修复后使用全新输出目录。采集返回成功才执行离线检查和打包。

第二次启动 `results/mlp-block-dispatch/20261101-172741` 仍在DCU前阻塞，新增条目仅为用户回传的 `capture.IUOXOjWi.tar.gz`。补充允许该精确文件（共11项），不允许其他 `capture.*.tar.gz`，不读取或覆盖归档；其他前后身份核对规则不变。

第三次启动 `results/mlp-block-dispatch/20261101-172928@19dd557` 已通过工作区检查与6项本地结构检查，但进程中的TunableOp enabled/tuning至少一项开启，因此在 require_runtime 停止，hardware仍为NOT_RUN。此前命令遗漏进程启动环境设置。下方命令明确在Torch导入前仅对本次Python进程设置 `PYTORCH_TUNABLEOP_ENABLED=0`、`PYTORCH_TUNABLEOP_TUNING=0`；不改变父shell环境、不逐模块切换、不读取旧调优表作为本轮solution来源。原运行时检查与固定solution保持不变。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin feat/mlp-block-dispatch
git switch feat/mlp-block-dispatch
git pull --ff-only origin feat/mlp-block-dispatch
git status
git log -1 --format='%H %s'
ls -lh mlp_block_dispatch/core.py mlp_block_dispatch/solution.py tools/run_mlp_block_dispatch.py tools/check_mlp_block_dispatch.py tools/review_mlp_block_dispatch.py
python tools/check_mlp_block_dispatch.py
git diff --check
RUN="results/mlp-block-dispatch/$(date +%Y%m%d-%H%M%S)"
if PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0 \
  python tools/run_mlp_block_dispatch.py --out "$RUN"; then
  if python tools/review_mlp_block_dispatch.py "$RUN"; then
    tar -czf "${RUN}.raw-results.tar.gz" "$RUN"
  fi
fi
cat "$RUN/status.json"
```

失败保留本轮目录，修复后新建目录；不选latest、不自动重试。离线检查只复算该精确目录的哈希、覆盖、数值标志、随机反序排列与统计；不是重新执行张量数值检查。
