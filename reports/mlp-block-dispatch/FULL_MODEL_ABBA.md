# Block-local MLP dispatch：完整模型 A/C ABBA 冻结协议

后续实测：`full-model01@f4c29c5` 已完成，原只读检查器复算为 **PERFORMANCE_CANDIDATE**，四负载均值和减少2.389456%，公开参考92160/92160、A/C配对46080/46080。详见[独立实测审查](full-model01/REVIEW.md)。以下保留启动前的冻结协议及历史未测状态，不修改原规则。

2026-11-01。用户已授权继续。工具与本地离线测试完成，真实 DCU 完整模型 ABBA **NOT_RUN**，没有端到端成绩，没有合并 integration/main。

## 问题与比较对象

验证已通过新轮 Gate2 的 native decode MLP 能否加速完整 `generate(prefixes, max_new_tokens)`。A=`qk_joint_rope`，C=`mlp_block_dispatch`。保持原联合 RoPE、grouped QKV、Math SDPA、custom GELU、动态 KV 和 FP32；C 只在受支持的 decode 使用冻结 native MLP，prefill 用原 MLP。不是相对 baseline 的总优化收益。

计算实现仍冻结于 `3c7075a5b47bc36589a976184143451ef9bb2f6c`，不修改 solution、native GEMM、phase dispatch、baseline、public_test 或 Benchmark。运行前逐项检查冻结计算源码，并确认 Benchmark 及其 helper 与接受的 Gate2 一致。

永久保留 **ORIGINAL_GATE2=GATE2_FAILURE**；预注册唯一复测 **REPEAT_GATE2=GATE2_PASS**。接受 R1 的依据见 [独立审查](stability-repeat01/REVIEW.md)，不是撤销 R0。原局部 decode 收益不复用为本轮完整模型时间。

## 前置证据与运行身份

本轮要求存在服务器原回传包，服务器实际路径为 `results/mlp-dispatch-gate2/stability-repeat01.raw-results.tar.gz`，本地审查副本位于 `data/`。使用 `--gate2-archive` 显式指定路径，不搬动原包、不自动搜旧结果。SHA256 必须为 `9eddca3cd9355e438695fffa486c6a9f0f01d31857d16c9da174c91dd54695b0`。只读解到本轮 `gate2-prerequisite/`，原完整 checker 重新核对全部证据、48 scope 原计时与 TOKEN_PASS 前置；不是仅信任 PASS 标志。

前后及每进程之间保存并核对分支、HEAD、源码哈希与完整工作区条目；仅保留既有 checkout 规则允许的根目录未跟踪数据包等。禁止 reset/stash/覆盖已有结果。运行提交在最终交付中给出，所有新增工具随该提交冻结。

每 worker 前后环境完整等于接受 Gate2 的相应 environment JSON：Python/Torch/HIP、BW/gfx936、FP32/TF32/matmul、TunableOp 关闭、QK/grouped QKV 开启、BLAS/DTK/动态库哈希、线程和其余已记录项均检查。差异直接停止，不静默调整后继续。启动器仅明确设置原已用的 TunableOp=0、tuning=0、QK=1、grouped QKV=1 和同一 PYTHONHASHSEED；缓存路径与线程仍由原 configure_runtime 设置。

模型配置/权重资产/tokenizer/参数 schema、Attention/Block/generate/reset 代码身份、元数据与前置 Token 接受时各自 A/C 身份逐项对应；C 额外核对 27 层、54 个真正绑定的 LinearPlan.forward 及 native 库身份。完整序列实际路由计数是历史 Token 门槛证据；本轮只验证实际安装和绑定，不宣称重新观察了所有计时调用的 native 入口。

## 唯一执行序列与样本量

只运行一组 **A1→C1→C2→A2**，四个独立新 Python 进程，模型各加载一次。顺序不随机，不自动重跑。每进程都按原 public_cases 顺序测全部四负载：B1/P32/G256、B8/P32/G256、B4/P32/G512、B4/P512/G64。

原 `tools/benchmark_inference.py` 每负载预热 3 次（原 warmup_prefixes，完整生成长度），正式 5 次（原 prefixes、参考和完整长度）。共 48 次预热和 **80 次正式生成**；每侧各负载 10 次正式样本。每次 reset、同步、计时起止和一致率计算沿用原工具，不改变容差或参考，不用短窗口替代。

原计时为同步后的 generate CPU 墙钟加末尾完成同步；模型加载、reset、前置同步、输出核验/落盘、环境核查、进程快照均在对应计时间隔之外。不添加 generate 包装、不修改模型方法、不挂计时 hook、不调用 Profiler，不进行额外数值/路由推理。

输出记录通过替换 Benchmark 所调用的 public_test.validate_outputs 函数实现：原校验先执行，随后复制结果到原始记录；该函数只在原计时结束后（以及参考/预热校验阶段）调用。记录 I/O 会影响调用之间的间隔，因此这是带外输出归档条件下的完整模型实验，不主张调用之间的环境完全无扰动。测量仍由原 Benchmark 计时，不能将进程总耗时当作 generate 时间。

## 数值验收与停止规则

所有正式原始输出字符串与一对一 canonical Token ID 均保存，逐样本逐位置重新与公开参考比较；每次完整长度先验证，不能用 zip 截断掩盖缺失。80 次正式生成的公开参考总比较数为 **92160**；A1/C1 与 A2/C2 对应迭代另比较 **46080** 个 A/C Token 位置。两种总数对应不同比较，不相加作为独立样本。

任一正式输出失配，保存原输出及首差 load/sample/零起始 position/Token/prefix，标 NUMERICAL_FAILURE，立即停止后续进程；不删不利调用，不补采，不以历史输出替代。参考/预热只验证原格式与长度，不将 warmup_prefixes 与正式参考比较。运行、环境、身份或文件异常则标 INCONCLUSIVE，保留部分产物并停止。健康进程不因性能趋势提前停止。

原 generate 的受限 greedy 输出 Token 一致不等于所有 logits 或中间 tensor 逐 bit 一致。本轮不新增 logits 捕获。

## 性能统计与决策（事先冻结）

沿用 `review_qk_joint_rope.benchmark` 已有完整模型保守规则，仅将其候选 B 明确命名为本轮 C：

- 各负载 A 为 A1+A2 的 10 次原始时间均值，C 为 C1+C2 的 10 次均值；同时列出逐次值、stdev、CV、两对进程均值差 C1−A1 / C2−A2，以及是否 max(C)<min(A)。不删除离群值，不筛选窗口，不切换统计口径。
- 聚合是四负载各自均值的和；改善比例 `1−sum(C_mean)/sum(A_mean)`。不是 token 加权吞吐，也不是官方竞赛得分。
- 只有数值/证据完整，四负载都满足两个配对方向为正（两项 C−A<0）且全部 C 样本低于全部 A 样本，才记 **PERFORMANCE_CANDIDATE**。
- 若完整数据的聚合 C≥A，记 **NO_MEASURABLE_GAIN**；若聚合更快但未满足全部保守条件，记 **INCONCLUSIVE**。无论何种性能结果均完成四进程后复核，不自动重跑直到有收益。
- **NUMERICAL_FAILURE** 优先于性能结论；缺失/损坏/环境漂移均不能产生性能候选。退出码 0 可表示性能候选或完整无收益结果；退出码 1 也可能是证据完整但性能不确定，必须阅读 report/status，不一概视作运行崩溃。

每负载只有两对独立进程，进程内 5 次调用相关；不把 80 次调用当作 80 个独立环境试验，不建立伪 bootstrap CI，不宣称跨会话稳定。固定 ABBA 可抑制部分线性漂移，不能识别非线性位置或外部负载影响。进程列表只是上下文，不证明 DCU 独占。

即使 PERFORMANCE_CANDIDATE，也只建议后续评审，不自动合并 integration/main、不自动启动第二轮、Profiler 或其他测试。

## 工具、产物与本地验证

- `tools/run_mlp_dispatch_abba.py`：冻结前置、四新进程顺序、每阶段日志/命令/时间/进程快照、前后身份、完整文件哈希；不导入 Torch 或执行模型本身。
- `tools/mlp_dispatch_abba_worker.py`：同一测量进程核查运行身份；直接执行原 Benchmark，只在计时外归档校验后的输出。
- `tools/mlp_dispatch_abba_common.py`：固定配置、原包安全解包、完整 manifest 校验和保守统计。
- `tools/review_mlp_dispatch_abba.py`：只读独立复算完整前置、身份/环境、逐次时间/原始输出/Token/统计；不运行推理。可拒绝文件哈希损坏、缺测及成功标志掩盖的真实失配。
- `tools/check_mlp_dispatch_abba.py`：本地 7 项策略与证据测试，使用明确合成时间且只在临时目录创建测试产物；复用真实前置包核对读取链路，**不是 DCU 验收**。

新 session 保存 config/cases、前后 identity、implementation、完整 Gate2 原前置目录、四进程日志/状态/环境/runtime/encoded inputs/token map、每进程唯一 raw Benchmark 目录及 36 条 reference/warmup/measured 输出记录、processes、report/status、evidence-sha256。原 Benchmark 输出目录虽由原工具命名，但每进程必须恰好一份 result，不取 latest，不猜旧目录。

本地 7 项测试通过，工具 CLI/语法检查及 git diff --check 通过；真实 worker 执行、80 次时间和 Token 结果仍等待服务器。本机无 DCU，未把合成时间写入正式报表。

## 服务器执行

新增工具提交推送后执行，预期分支 `feat/mlp-block-dispatch`；以交付的精确提交号核对 HEAD。固定本轮路径，任何路径已存在即停止，不更名自动重跑。正常结束或失败均回传本轮完整包。

```bash
(
cd /root/progen2-contest || exit 1
git status
git branch --show-current
test "$(git branch --show-current)" = feat/mlp-block-dispatch || exit 1
git pull --ff-only origin feat/mlp-block-dispatch || exit 1
git log -1 --format='%H %s'
ls -lh tools/run_mlp_dispatch_abba.py tools/mlp_dispatch_abba_worker.py \
  tools/mlp_dispatch_abba_common.py tools/review_mlp_dispatch_abba.py \
  tools/check_mlp_dispatch_abba.py \
  results/mlp-dispatch-gate2/stability-repeat01.raw-results.tar.gz || exit 1
GATE2_ARCHIVE=results/mlp-dispatch-gate2/stability-repeat01.raw-results.tar.gz
python tools/check_mlp_dispatch_abba.py --gate2-archive "$GATE2_ARCHIVE" || exit 1
git diff --check || exit 1
mkdir -p results/mlp-dispatch-abba || exit 1
RUN=results/mlp-dispatch-abba/full-model01
for FILE in "$RUN" "$RUN.log" "$RUN.offline-review.json" "${RUN}.raw-results.tar.gz"; do
  if test -e "$FILE"; then echo "路径已存在，停止：$FILE"; exit 1; fi
done
python -u tools/run_mlp_dispatch_abba.py --gate2-archive "$GATE2_ARCHIVE" --out "$RUN" > "$RUN.log" 2>&1
RUN_EXIT=$?
python tools/review_mlp_dispatch_abba.py "$RUN" > "$RUN.offline-review.json" 2>&1
REVIEW_EXIT=$?
echo "runner=$RUN_EXIT reviewer=$REVIEW_EXIT"
tail -n 50 "$RUN.log"
cat "$RUN/status.json"
cat "$RUN.offline-review.json"
git status
git rev-parse HEAD
tar -czf "${RUN}.raw-results.tar.gz" "$RUN" "$RUN.log" "$RUN.offline-review.json" || exit 1
sha256sum "${RUN}.raw-results.tar.gz"
)
```

运行中可在另一终端查看精确文件 `results/mlp-dispatch-abba/full-model01.log` 和当前阶段的 `A1.log/C1.log/C2.log/A2.log`。不按 latest 查找。新结果回传后再独立审查，不预先填入任何性能结论。
