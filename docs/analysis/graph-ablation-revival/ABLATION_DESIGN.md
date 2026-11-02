# 冻结实验协议与服务器步骤

数值证据格式为 `evidence_version=2`，旧格式缺少成功案例原始位模式，不能用于本轮验收或四负载晋级；须启动全新目录。先行静态审计提交 `29d492a`；基点、调用路径和数值风险以 STATIC_AUDIT.md 为准。所有实验保持FP32与原有greedy规则。正式入口、baseline、public_test、benchmark、权重文件、输入及计时规则均不改。源码仅增加独立实验目录与运行/复核工具，不合并历史功能分支。

## 候选、控制与顺序

A 为 `graph_ablation` 的 control：原完整 `_step` 相同字节码、原 Prefill、原 Graph 生命周期；为公平评价A4，所有组均预备约729MiB恢复布局的备用QKV权重。因此A的绝对时间不能直接当原正式入口成绩。

默认五项：A3 `no_native_mlp` → A5 `no_custom_gelu` → A2 `no_joint` → A1 `no_expanded` → A4 `no_grouped_qkv`。每个B相对完整A只改变表中的一项；没有全部关闭组，也不逐轮累积关闭。A1是compact缓存表示实验，不是重新计算sin/cos。

独立 R1 `revive_double_add` 单独启动、单独会话，不允许与任一五项组合或混入同轮候选列表。运行器明确拒绝该组合。

先执行 tokens-control，再按以上顺序完成所有选中候选的门槛，最后才开始任一性能worker。失败候选停止并保存原始文件，继续下一项独立候选，不调参、不重试。

## 设备门槛

- 加载/编译成功，真实 gfx936/严格FP32/TunableOp关闭。保存原生库、Torch/HIP/配置、实际模型源码、全部权重/Tokenizer内容哈希及环境变量；不使用旧性能缓存。
- RoPE device-position：B1/B4/B8的真实packed views、位置0/31/287/575/context末位；同一个Graph修改设备position后回放，对原adapter做eager/graph共30项逐位比较。不是CPU模拟。
- 每个候选四公共负载完整输出都100%匹配随包参考（4608位置），非有限logits失败。
- 五个无调用方reset短请求：A/同形状不同内容/A/B8/A。检查原始输出、同形状KV地址及capture计数复用、跨形状重捕获、54个互异FP32 KV、设备counter/position/visible推进。候选生命周期输出逐项匹配同轮control。
- R1另做B1/B4/B8的随机与NaN/sign/幅值边界位模式检查，保存并重算原历史保守LLVM/ISA门：两次依赖的FP32 add、无relaxed flags、保留NaN选择/quiet、不用FP64，fusion/denorm/reorder选项不变。该检查仍需人工ISA审核，不冒充形式化证明。
- R1在四负载真实请求状态上各做一次额外、不计时的eager完整step，逐层核对实际三输入的双Add输出位模式（108个边界）；不把这些观察器加进被测Graph。之后恢复logits引用并清空请求状态。新候选Graph仍需独立完整Token与生命周期通过。
- 所有成功和失败的数值检查都保存逻辑输入、shape/stride/storage_offset、相关RoPE表行、参考和候选输出的原始FP32位模式到 `numerical/*.json`，绑定case、runtime及源码身份哈希。离线逐份重算位一致，严格核对完整batch/position/mode组合；缺原始文件或仅有布尔结论均失败。
- Capture失败立即停止、无eager fallback；源码身份或环境变化、输出缺失/不可复算均阻止性能判断。

## 性能协议

`tools/benchmark_inference.py` 原样执行：warmup3/repeat5，完整generate计时含当前编码、真实Prefill、KV拷贝、Decode及输出转换。输出/诊断写文件在原计时区间外。

1. screen：每候选独立新进程 A1→B1，仅B1/P32/G256和B8/P32/G256。保存全部样本，**所有screen结果均标INCONCLUSIVE**，不能凭一次进程判断约1%收益。
2. abba：人工根据screen选择一个候选，再启动新会话 A1→B1→B2→A2；每进程依然两个负载、3/5。再次执行完整数值/生命周期门；不使用screen样本充数。
3. frozen conservative gate：逐负载两对进程均值同方向、全部十个B与A样本严格分离、总体均值降时>1%，才标REMOVE_BETTER；反向满足则KEEP_BETTER；其他INCONCLUSIVE。R1使用REVIVAL_PERFORMANCE_CANDIDATE/PERFORMANCE_BLOCKED/INCONCLUSIVE。1%不是估计的设备噪声上界；样本不足、重叠或小收益均不晋级。原样本一律不剔除。
4. four：仅接受同源码/同环境、两负载已通过的ABBA原目录，以`--abba-evidence`绑定并完整复制进入本轮归档；重新通过门后运行四负载ABBA。B1/B8混合方向时保留逐负载结论，不自动形成统一推荐。

所有阶段独立进程串行，不启动Profiler或后台负载。ps快照仅供人工核查，不宣称能证明DCU空闲。运行前由操作者确认独占/空闲窗口；设备频率/温度稳定性未测时保留不确定性。没有官方比赛分数、自动merge或自动部署。

## 服务器首轮：五项消融

以下命令在已同步分支上运行，拉取失败即停止，不stash/reset/覆盖。会话目录必须全新；即使worker失败也执行本轮离线复核与归档。

```bash
set -euo pipefail
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/graph-ablation-revival
git pull --ff-only origin feat/graph-ablation-revival
git status
git log -1 --format='%H %s'
ls -lh graph_ablation/solution.py tools/run_graph_ablation.py tools/review_graph_ablation.py tools/check_graph_ablation.py
python tools/check_graph_ablation.py
RUN="results/graph-ablation/$(date +%Y%m%d-%H%M%S)-screen"
mkdir -p "$(dirname "$RUN")"
set +e
python -u tools/run_graph_ablation.py --phase screen --out "$RUN" 2>&1 | tee "${RUN}.log"
RUN_RC=${PIPESTATUS[0]}
python tools/review_graph_ablation.py "$RUN" > "${RUN}.offline-review.json"
REVIEW_RC=$?
set -e
printf 'RUN_RC=%s REVIEW_RC=%s\n' "$RUN_RC" "$REVIEW_RC"
cat "${RUN}.offline-review.json"
tar -czf "${RUN}.tar.gz" "$RUN" "${RUN}.log" "${RUN}.offline-review.json"
```

## R1 独立首轮

在同一分支检查并更新后，于独立空闲窗口执行；不与上一步并行。

```bash
set -euo pipefail
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
git switch feat/graph-ablation-revival
git pull --ff-only origin feat/graph-ablation-revival
git log -1 --format='%H %s'
ls -lh graph_ablation/residual.py graph_ablation/artifacts.py tools/run_graph_ablation.py
RUN="results/graph-ablation/$(date +%Y%m%d-%H%M%S)-double-add"
mkdir -p "$(dirname "$RUN")"
set +e
python -u tools/run_graph_ablation.py --phase screen --variant revive_double_add --out "$RUN" 2>&1 | tee "${RUN}.log"
RUN_RC=${PIPESTATUS[0]}
python tools/review_graph_ablation.py "$RUN" > "${RUN}.offline-review.json"
REVIEW_RC=$?
set -e
printf 'RUN_RC=%s REVIEW_RC=%s\n' "$RUN_RC" "$REVIEW_RC"
cat "${RUN}.offline-review.json"
tar -czf "${RUN}.tar.gz" "$RUN" "${RUN}.log" "${RUN}.offline-review.json"
```

返回这两个确切目录的原始包后进行人工审查；不能拿先前旧目录替代。raw result.json、outputs/lifecycle/operator、编译产物、环境、库/资产/源码身份、完整worker日志、退出码及哈希清单均保留。失败退出不等于证据可丢弃。最终离线复核异常也返回非零，不被worker完成状态覆盖。数值文件纳入完整哈希清单，回传时必须保留。

## 选择后续阶段

仍先执行上方完整进入目录、status/fetch/switch/pull/log/ls步骤。然后把候选与本轮ABBA路径显式填入，不自动挑旧目录。

```bash
# 单个例子；仅在审查screen后选择，不能把示例理解为已经有收益
VARIANT=no_native_mlp
RUN="results/graph-ablation/$(date +%Y%m%d-%H%M%S)-abba-$VARIANT"
python -u tools/run_graph_ablation.py --phase abba --variant "$VARIANT" --out "$RUN"
python tools/review_graph_ablation.py "$RUN"
# 四负载另建新目录，必须提供刚才通过门槛的ABBA完整目录
ABBA_RUN="$RUN"
RUN="results/graph-ablation/$(date +%Y%m%d-%H%M%S)-four-$VARIANT"
python -u tools/run_graph_ablation.py --phase four --variant "$VARIANT" --abba-evidence "$ABBA_RUN" --out "$RUN"
python tools/review_graph_ablation.py "$RUN"
```

后续也需按首轮方式tee/保留失败码/归档，禁止只回传汇总。复核不启动硬件；回传后在本地独立重算，再提交原始证据及审核报告，等待人工评审。测试通过本身不授权合入integration/main。
