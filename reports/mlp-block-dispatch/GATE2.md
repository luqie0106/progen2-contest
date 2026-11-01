# Block-local MLP dispatch：正式24场景Gate2

**最新独立复测：R1 GATE2_PASS；原轮R0 GATE2_FAILURE保留。** `stability-repeat01@c4673e1`的24/24案例、48/48scope、384项局部数值与1536条计时leg已完整复核，原门槛未变。原失败项本轮回退0.349337%，全部decode再次满足原stable_positive。独立审查接受R1作为新轮Gate2证据，可准备单独完整模型ABBA，尚未执行；不宣称跨会话整体稳定通过。详见[复测及新旧对照](stability-repeat01/REVIEW.md)。原轮唯一失败及原结论不改写，见[原失败审查](20261101-181601/REVIEW.md)。下文保留实施前协议及历史状态。

状态：实现及本地协议检查完成，**真实DCU Gate2未运行，当前INCONCLUSIVE**。用户已批准从TOKEN_PASS进入本阶段；本地无Torch/HIP/DCU，由用户在服务器执行。本轮不搜索solution、不修改计算候选、不运行完整模型Benchmark/ABBA或Profiler、不合并integration/main。

## 前置证据与冻结实现

- Token前置：`20261101-175606@8d883c7`，A/C与公开参考4608/4608，全序列prefill/decode实际入口通过。
- 固定原包为 `reports/mlp-block-dispatch/20261101-175606/artifacts/20261101-175606.raw-results.tar.gz`，SHA256 `ebf5f398fa503baaac1278b45ff3e6a88a98b55e1838cd07412f0ee21462b6ed`。
- 运行器将其解包到本轮session下的token-prerequisite，只读复算原始Token验收；不能拿status标志替代原始输出和路由。
- 当前计算相关文件必须仍与 `3c7075a5b47bc36589a976184143451ef9bb2f6c` 一致；复用统计、计时和捕获工具的源码还须与Token验收时记录一致。本轮只新增Gate2工具，不改baseline、public_test、Benchmark、容差、分派、native.cpp、six solutions或已有原始证据。
- 每次新建独立结果目录。保存完整工作区条目并检查前后分支/HEAD/源码一致；根目录未跟踪数据归档按现有规则保留，源码改动和未知脚本仍阻止执行。

## 24场景及两种计时范围

新的实际joint-QK控制模型四负载各生成两步，捕获真实block输入、past和kwargs；保存全27层元数据，0/13/26层×四负载×prefill/decode共24个案例。M覆盖1/4/8/32/128/256/2048，M4的两个不同负载分别保留。捕获仅用于新输入，不重新测完整Token，也不把旧timing复用为Gate2。

A为原joint-QK block。候选C在隔离的实际block副本中调用冻结的同一个install函数，创建54个原native plan；共享原模型参数、激活和dropout，不复制整份模型，不改变Attention及KV。与已验收的候选Solution相同的唯一计算差异是MLP分派/native solution；副本仅用于同输入配对。

每个案例分别检查：

1. **block**：真实完整block调用，含LayerNorm、Attention、阶段分派、MLP、Residual和返回KV，覆盖实际接入成本。
2. **mlp_bound**：同一实际LN输出下的原MLP与预绑定候选执行体；decode阶段选择在计时外，明确不是生产block成本。

共24案例、48个计时scope。保留已有单独MLP门槛，并额外要求完整block门槛，防止隔离MLP收益掩盖实际分派回退。两scope不能相加或相减作为成本拆分。

## 数值、入口和计时规则

全部24案例在计时开始前，分别对两scope执行A0/C0/A1/C1，记录A/C两轮交叉比较及各自重复比较。完整block比较整个返回树（含KV），隔离MLP比较输出；共384项tensor比较。继续使用原rtol=1e-4、atol=1e-5、finite FP32规则，记录bitwise差异但不把容差检查冒充Token验收。失败保存对应原始输入与输出tensor并停止，不进入性能测量。

计时外临时观察原MLP Linear和实际bound LinearPlan.forward入口，确认两侧prefill走原ATen、C decode走native、实际M符合捕获。观察后恢复原预绑定函数，移除所有hooks；计时热路径没有新Counter或代理。该记录不是设备kernel trace。

复用原 `mlp_native_screen.abba/timed`：每侧5次预热，8个ABBA block，每leg16调用，顺序A→C→C→A。原统计实现内部第二组标签为B，在此明确映射为候选C，不是另一个优化组。墙钟包含调用/分配/输出生命周期/末尾同步，host_enqueue含可能的runtime或allocator等待，不是纯CPU或kernel时间。

每个scope、每个案例复用原 `mlp_native_common.paired` 规则：

- **decode**：必须stable_positive，包括均值和中位数更快、95%配对block-bootstrap节省下界>0、至少75% block方向为正、前后半程均为正、原预声明8-MAD过滤复核也为正。
- **prefill**：候选均值不超过A的1.01倍；不要求原样计算的prefill也产生稳定正收益。
- 原始leg全部保留，不删除离群记录；MAD复核沿用原规则，不修改统计函数。
- 两个scope全部满足才记该案例通过；24个案例全部通过才GATE2_PASS。不事后删除失败案例、挑更快的scope或放宽阈值。局部性能失败仍完成其余案例，保存完整48项结果；数值/运行错误则停止。

合计1536条计时leg，不是1536个独立环境实验；同会话置信区间不能证明跨会话稳定性。模型与环境必须匹配Token前置包，包括实际权重/config/tokenizer哈希及Torch/HIP/架构/FP32/BLAS设置。

## 产物与判定

`tools/run_mlp_dispatch_gate2.py` 保存前后identity、固定Token前置证据及复算、config/cases、模型及native库身份、前后环境、真实捕获输入、局部数值、实际入口、原始raw.jsonl、48项gate2-cases、status及完整证据哈希。完整进程日志保存为本轮目录旁的`.log`并一起打包。

`tools/review_mlp_dispatch_gate2.py`只读核对哈希、Token前置、模型/环境/分派、384项数值标志、48条入口记录、1536条leg及原统计重算，浮点仅沿用明确的小容差处理跨Python舍入；门槛布尔严格核对。

- GATE2_PASS：24案例的两scope全部通过，可建议下一轮完整模型ABBA，**不自动运行**。
- GATE2_FAILURE：数值完整但至少一个scope不满足既有性能门槛，暂停晋级，保留全部案例。
- NUMERICAL_FAILURE：局部数值失败，停止计时和晋级，不放宽规则。
- INCONCLUSIVE：环境、身份或证据不完整，不宣称通过。

本地测试验证decode稳定收益、prefill恰好1%边界、乱序/缺失/非有限计时拒绝、真实归档前置及冻结源码、合成完整审查和缺失leg拒绝。合成数据只在临时测试目录存在，不是硬件证据。

## 服务器步骤

拉取或本地检查失败时停止，不reset/stash/删除已有产物。提交推送后：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin feat/mlp-block-dispatch
git log -1 --format='%H %s'
ls -lh tools/run_mlp_dispatch_gate2.py tools/review_mlp_dispatch_gate2.py \
  tools/check_mlp_dispatch_gate2.py \
  reports/mlp-block-dispatch/20261101-175606/artifacts/20261101-175606.raw-results.tar.gz
python tools/check_mlp_dispatch_gate2.py
python tools/check_mlp_block_dispatch.py
python tools/check_mlp_dispatch_tokens.py
git diff --check

mkdir -p results/mlp-dispatch-gate2
RUN="results/mlp-dispatch-gate2/$(date +%Y%m%d-%H%M%S)"
echo "$RUN"
if python -u tools/run_mlp_dispatch_gate2.py --out "$RUN" > "$RUN.log" 2>&1; then
  echo "GATE2_PASS"
else
  echo "本轮未通过；保留证据，不启动后续性能测试"
fi
tail -n 50 "$RUN.log"
if python tools/review_mlp_dispatch_gate2.py "$RUN" > "$RUN.offline-review.json" 2>&1; then
  echo "离线复核通过"
else
  echo "请回传本轮完整证据"
fi
cat "$RUN/status.json"
tar -czf "${RUN}.raw-results.tar.gz" "$RUN" "$RUN.log" "$RUN.offline-review.json"
sha256sum "${RUN}.raw-results.tar.gz"
echo "结果包：${RUN}.raw-results.tar.gz"
```

运行期间可在另一个终端对上方打印的精确`$RUN.log`查看进度；不查询latest或另一个旧目录。原始包下载后再做本地只读复核，运行身份与最终逐案例判定另行归档。
