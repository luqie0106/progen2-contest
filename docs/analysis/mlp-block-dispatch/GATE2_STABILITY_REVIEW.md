# Block-local MLP dispatch Gate2 失败归因与稳定性审查

审查日期：2026-11-01。最终结论：**REPEAT_JUSTIFIED**。

后续进展：预注册唯一复测 `stability-repeat01@c4673e1` 已完成，R1=GATE2_PASS；独立完整复核及接受新轮证据的理由见 [复测审查](../../../reports/mlp-block-dispatch/stability-repeat01/REVIEW.md)。R0=GATE2_FAILURE 保留。下文是启动复测前冻结的审查与协议，不追改历史判定或证据边界。

**ORIGINAL_GATE2=GATE2_FAILURE**。当前不允许完整模型 ABBA。

## 1. 执行摘要与保留决定

完整原包复核通过，原统计逐项复现：24 案例中 23 通过，48 scope 中 47 通过，1536 条 leg 完整。唯一失败仍是 `load3_b4_l32_g512:13:prefill / mlp_bound`，均值回退 1.020128%，不可改判。

保留计算候选及本轮全部 decode 正向证据。完整 Block decode 12/12 满足原 stable_positive，改善 2.852802%～3.262725%；隔离 MLP decode 12/12，改善 21.656475%～23.007705%。这些是同会话局部墙钟收益，不是完整 generate 加速比。

**候选已经只在 decode 使用 native MLP。** Prefill 保留原 MLP，完整 Block 仅增加短路阶段判断；失败的隔离 MLP 连这个判断也不执行。因此“最后只接 decode”的方向与现有实现一致，无需在本轮改分派。Prefill fallback 的无回退验收仍须保留，不能事后删除失败 scope。

没有发现可确认的计时边界、配对、数据处理或判定错误。存在固定顺序与位置混杂等设计限制，但现有数据无法证明其造成偏差。失败项前半程回退 0.018785%，后半程 2.037131%，配对块差值明显异质，支持一次独立、完整、事先冻结的复测；不能据此认定“只是噪声”。离线审查阶段未运行任何 DCU 实验、Benchmark、Profiler、完整模型 ABBA，未合并分支。用户随后认可审查结论并授权继续，现将审查材料与一次完整复测协议提交、推送；服务器实验仍由用户执行。

## 2. Git、环境和证据身份

|项目|核对结果|
|---|---|
|审查开始分支 / HEAD|`feat/mlp-block-dispatch` / `72b230f4c89ca7fc596257ee7b5a6aefa92d9aac`|
|开始工作区|干净；审查新增文件见第 13 节|
|原 Gate2 HEAD|`6e6409484e2cb3dd59fe0620b279f7d8325bd47c`|
|冻结计算候选|`3c7075a5b47bc36589a976184143451ef9bb2f6c`|
|原包|`data/20261101-181601.raw-results.tar.gz`|
|SHA256|`6c3c424360feed8da47dc46bd6710ef148fcfa6cd59ef290cbbb1591476dc84b`|
|原会话|`results/mlp-dispatch-gate2/20261101-181601`|
|源码|204 项记录哈希逐项对应原运行 HEAD 的 Git blob；前后 identity 相同|
|证据|原 manifest 全部 48 文件完整验证，包括输入 tensor、Token 前置包；使用完整原包而非 Git 内 raw 子集|
|环境|前后环境 JSON 完全相同；Python 3.10.16 / Torch 2.4.1 / HIP 6.1.25065 / BW、gfx936|
|数学设置|FP32，TF32=false，matmul precision=highest，OMP/MKL 线程数均为 1|
|TunableOp|**enabled=false、tuning=false**；两项环境变量均为 `0`|
|动态库|libtorch_hip、hipBLAS、hipBLASLt、rocBLAS 路径与 SHA256 保存在机器结果 environment 中|

任务材料及旧 REVIEW 中“TunableOp enabled，tuning=false”的文字有误，以原包 `environment-before/after.json` 为准。这是文档错误，不是可确认的测量协议错误，不追改旧报告。HIP 字段为 6.1.25065，Torch build config 另记 HIP Runtime 6.1.25085、DTK 根为 25.04，不混为同一版本字段。

A 是 `qk_joint_rope` 原 Block；C 是同参数下安装冻结 `mlp_block_dispatch` 的候选。统计工具的 **B 标签映射为本轮 C**，不代表历史 ATen dispatch 控制 B。所有重新计算使用的原检查器及统计 helper 先与原 identity 的源码哈希核对。

当前本机仅作 Python 标准库离线审查，无本轮 DCU 执行。原包只读解到临时目录，未覆盖、移动或删除原始证据。每条 leg 通过原包哈希、文件 manifest、case/scope/leg/block 及统一 identity 追溯，不是每条单独嵌入 identity。

## 3. 原 Gate2 完整复算

复用 `tools/review_mlp_dispatch_gate2.py` 和原 `evaluate/paired`，重新验证全部输入、模型资产与 Token 前置对应关系、冻结实现标志、27 层安装、参数共享、48 入口记录、384 局部 tensor 比较、48 scope 和原统计结果。

原始记录逐 scope 连续、每个 scope 正好 32 leg，leg 编号连续；每块严格 A/C/C/A，共 8 块。总数 48×32=1536。没有重复 scope、截断、缺失或异常退出。原 status 为 MEASURED / GATE2_FAILURE，完整进程日志保存在原包目录旁；新分析没有过滤任何样本。

|阶段 / scope|通过|结果|
|---|---:|---|
|decode / block|12/12|全部原 stable_positive|
|decode / mlp_bound|12/12|全部原 stable_positive|
|prefill / block|12/12|最大回退 0.193753%|
|prefill / mlp_bound|11/12|唯一回退超限 1.020128%|

机器结果 `cases` 保存完整 48 项原统计、逐项判定及诊断；`scope-comparison.csv` 保存全部 48 项窄表。不以平均跨案例收益覆盖单例失败。

历史 Token 前置包已重新完整复核：`20261101-175606@8d883c7`，计算候选仍为上述 `3c7075a`。A/C 及各自公开参考均 4608/4608，四负载完整，观察重放一致、全 27 层实际路由通过。本轮 384/384 仅是局部 finite/tolerance 比较（rtol=1e-4、atol=1e-5），不构成新的完整模型 logits/Token 逐 bit 证据。

## 4. 唯一失败项的原始统计

`load3_b4_l32_g512:13:prefill`，M=128，`mlp_bound`，全局零起始 leg 992～1023。

|指标|复算值|
|---|---:|
|A / C 均值|331.9999140625 / 335.38673828125 μs|
|C−A|3.38682421875 μs|
|相对回退|1.02012804079%|
|A×1.01|335.319913203125 μs|
|超出原上限|0.066825078125 μs|
|A / C 中位数|331.73971875 / 333.993125 μs|
|A / C 标准差|5.387649 / 5.312646 μs|
|A / C CV|1.622786% / 1.584036%|
|原 8-MAD 标记|A=0，C=0|
|节省量 A−C 的 95% 配对块 bootstrap CI|[-7.324109375, +0.572251855469] μs|

原 bootstrap：8 个块均值差，以块为单位有放回抽样 3000 次，固定 seed=20261101，原线性插值分位数；未改统计法。Prefill 判定严格为 C 均值≤1.01×A，CI 不参与替代判定。

0.066825 μs 是均值超过“1%边界”的距离，不是观察到的 A/C 差值，也不是测量分辨率。它约为单侧 leg 标准差的 1.2%，显著小于本轮离散度，但这不能把失败改成通过。每条 leg 是 16 次调用的摊销值；32 leg 也不是 32 个独立硬件会话。

## 5. Prefill A/C 实际调用与内存条件

源码位置：`tools/run_mlp_dispatch_gate2.py:98–133`；浅副本构造 `tools/mlp_routing_overhead.py:39–50`；原 `ProGenMLP.forward` 在 `progen2/models/progen/modeling_progen.py:236–241`；生产分派在 `mlp_block_dispatch/core.py:25–52`。

|核查层次|结论与证据|
|---|---|
|算术路径|CONFIRMED：prefill 两侧原 MLP.forward：fc_in→act→fc_out→dropout；不进 native|
|调用图|CONFIRMED：mlp_bound 两侧均一层 lambda→Module.__call__→同类 forward。C 在构造 lambda 时已选择 c.mlp，计时内无阶段判断；两个 lambda 代码对象及 MLP self 实例不同|
|参数与子模块|CONFIRMED：MLP 是不同浅副本；fc_in/fc_out 本身共享，weight/bias 是相同 Python 对象，act/dropout 同对象。不是仅数值相等的权重副本|
|输入|CONFIRMED：normalized=a.ln_1(x) 仅生成一次，同一 tensor 对象绑定到两侧 lambda，并由 jobs 持有至计时；shape/dtype/stride/device、值、底层 storage 相同，不是两次独立搬运|
|内存布局与对齐|两侧共享同一输入及 Linear 参数，故不存在“两侧分别复制造成的参数对齐差异”；实际地址/对齐数值未保存，标 UNKNOWN|
|输出/中间值|每次 forward 各自分配；allocator/cache 状态不保证相同，未保存分配跟踪，UNKNOWN|
|hooks / 包装|CONFIRMED：capture 的 prehooks 在 finally 删除；routes 的 Linear prehooks 删除且 _mlp_decode 恢复，全部观察与局部比较在计时前完成；无新增计时代理。浅副本可能共享 hook 字典，不等于残留 hook。无逐 job 全局 hook census，不能排除未记录外部 instrumentation|
|首次执行|全部数值及路由先运行；每 scope 再每侧预热 5 次。不存在“候选第一次 forward 完全没预热”的证据；是否足以稳定缓存/频率仍 UNKNOWN|
|性能环境|同进程同设备、同配置、同步后依次执行；时刻不同，缓存、调度、频率、其他进程状态未证明相同|

完整 Block 两侧共享 args/kwargs，但 LN 等中间输出在各自 forward 中重新生成，不能将 mlp_bound 的“同一 normalized storage”扩展为完整 Block 所有中间 storage 相同。完整 Block C prefill 执行短路条件，和失败 scope 的调用图有区别。

## 6. 计时机制、同步与顺序审查

`tools/mlp_native_screen.py:10–30`：每 leg 先 `torch.cuda.synchronize()`，再 CPU `perf_counter_ns`；循环 16 次调用；记录 host_enqueue；末尾同步后记录 wall。前置同步不计时，末尾同步及等待计时；不是 GPU event，不是裸 kernel 时间。上一 leg 已同步，支持不存在该进程前腿未完成设备工作的直接串入，但无法隔绝其他进程的设备活动。

局部 result 在循环中保留到下一次赋值，最后一个输出在返回后释放；输出创建、部分销毁与分配生命周期属测量范围。两侧计时写法相同，没有证据证明生命周期差异造成失败。

每侧预热 5 次，顺序固定先 A 再 C，随后同步；无自适应预热或重试。8 块均 A→C→C→A：块内有 A-first 与 C-first 相邻对，平均位置均为 1.5，可抵消理想线性时间漂移；**并非 ABBA/BAAB 块顺序随机或平衡**。A 永在外侧、C 永在内侧，非线性位置效应、切换方向、缓存效应与变体混杂；仅凭本次记录不能识别因果。跨 scope 顺序固定 sorted(case)，每案 block 后 mlp_bound，没有时戳记录间隙；前后半程分析是样本序号，不是秒级趋势。

`host_enqueue` 含 allocator/runtime 等可能等待；wall−enqueue 是尾部完成等待与计时开销的残差，不能解释成全部 DCU 时间或独立 kernel 时间。未发现重复同步漏计、A/C 配错、统计标签混淆或遗漏样本。原 warmup=5 与 helper 实际 5 一致。

## 7. POST-HOC DIAGNOSTIC：配对顺序、漂移与异质性

下列统计只解释稳定性，不替代原 Gate2 判定，不删样本、不选择有利窗口。

|块（零起始）|C−A μs|
|---|---:|
|0|-1.973500|
|1|+7.408750|
|2|-0.799094|
|3|-4.384750|
|4|+8.842219|
|5|-1.744406|
|6|+9.496562|
|7|+10.248812|

4 块 C 更快、4 块更慢，差值标准差 6.133455 μs，范围 [-4.384750,+10.248812]。前四块 A/C=334.575906/334.638758 μs，回退 0.018785%；后四块 A/C=329.423922/336.134719 μs，回退 2.037131%。两侧变化不同，不能只称共同线性漂移。

A-first 相邻对（slot1−slot0）的 C−A 均值为 +3.662789 μs；C-first 相邻对（slot2−slot3）为 +3.110859 μs，两者都为正。因此没有证据表明“只要交换先后就翻转差值”。这也不能排除外侧/内侧位置混杂，因为没有 BAAB 块。

四位置平均时间为 [331.780742,335.443531,335.329945,332.219086] μs。A 单侧样本序号斜率 -0.473962 μs/leg，C 为 +0.145347 μs/leg；块差值斜率 +1.266503 μs/block。仅是描述性最小二乘，没有显著性或硬件因果主张。块差值 lag-1 自相关为 -0.249411（分母为全部 8 个中心化平方和），n=8 太少，不能据此证明独立或排除时间相关。

host_enqueue A/C=176.373207/176.664289 μs，差 +0.291082 μs；wall−enqueue A/C=155.626707/158.722449 μs，差 +3.095742 μs。墙钟差主要体现在尾部残差，支持进一步审视完成等待，但不能定位为 GEMM 变慢或设备根因。

32 条按执行顺序的原值及全局 leg 编号见 `failed-scope-sequence.csv`；全部 scope 的同类诊断在 JSON。没有 per-call 样本、wall timestamp、设备时钟/温度、其他进程、CPU 调度或 allocator trace；明确保留 UNKNOWN。

## 8. POST-HOC DIAGNOSTIC：所有 prefill 横向比较

回退=(C/A−1)×100%，负数为改善。两 scope 独立测量，不能相减归因 dispatch 成本。

|负载|M|层|MLP A μs|MLP C μs|MLP 回退 %|Block 回退 %|
|---|---:|---:|---:|---:|---:|---:|
|B1/P32/G256|32|0|178.789387|179.023012|+0.130671|+0.129155|
|B1/P32/G256|32|13|179.444961|179.522086|+0.042980|+0.049060|
|B1/P32/G256|32|26|179.035754|179.638254|+0.336525|+0.138202|
|B8/P32/G256|256|0|404.884016|404.409180|-0.117277|+0.122337|
|B8/P32/G256|256|13|402.827328|401.452480|-0.341299|+0.006176|
|B8/P32/G256|256|26|396.043867|397.828371|+0.450582|-0.073093|
|B4/P32/G512|128|0|319.873184|318.531891|-0.419320|-0.014083|
|B4/P32/G512|128|13|331.999914|335.386738|+1.020128|+0.193753|
|B4/P32/G512|128|26|342.140438|338.652734|-1.019378|+0.049073|
|B4/P512/G64|2048|0|2305.097547|2305.715305|+0.026800|+0.005872|
|B4/P512/G64|2048|13|2311.928023|2309.756582|-0.093923|-0.018136|
|B4/P512/G64|2048|26|2283.120937|2280.988242|-0.093411|-0.007723|

同 M 的 0/26 层方向与失败层相反；第 13 层其他 M 没有一致回退；不支持“所有 prefill 或同 shape 均固定退化”的简单解释。对应完整 Block A847.478527/C849.120539 μs，回退 0.193753%，原节省 CI [-2.845348,-0.587461] μs：该 scope 有负向信号，不能说生产成本严格为零。由于独立时窗、不同中间分配与完整调用图，不可用 Block 通过覆盖隔离 MLP 失败，也不可单凭别层改善认定噪声。

## 9. 归因等级与协议结论

|可能原因 / 事实|等级|判断|
|---|---|---|
|失败 scope 的 native GEMM 或阶段 dispatch 开销|CONFIRMED 排除直接执行成本|源码及实际路由证明此 scope 未执行这些路径；不排除进程先前活动的间接状态影响|
|不同输入值、权重副本或参数布局造成 A/C 差异|CONFIRMED 排除此构造解释|同输入对象、同 Linear/参数对象|
|同代码在不同时刻的墙钟变化|CONFIRMED|原值有差异、块内符号混合、前后半程不一致|
|固定位置混杂|CONFIRMED 设计限制|全部 ABBA；没有 BAAB，可识别性不足；不是已证明的偏差根因|
|测量条件不稳定可能影响边界判定|INFERRED|离散度、异质性与窄边界支持，不能定量证明失败概率|
|CPU 调度、外部负载、频率/温度、缓存、allocator、lazy init|UNKNOWN|未采集足够独立证据，预热是否充分未知|
|明确计时或统计协议错误|未发现|原预注册规则、同步、配对、计算及数据覆盖均一致|

因此不选择 PROTOCOL_DEFECT，也不以 UNKNOWN 根因阻止全部后续工作：现有原始差值异质性和前后变化已足以支持一次独立完整复测，选择 **REPEAT_JUSTIFIED**。历史 decode 证据保留其原会话适用范围，固定顺序限制同样适用于 decode；没有确认证据要求撤销它，也不能据此宣布跨会话稳定。

## 10. 下一轮正式 Gate2 预注册协议（已认可，尚未执行）

目的：检验同一候选、同一协议的独立会话重复性，不是搜索更好结果。可检验假设：失败项的差值与后半程放大能否在独立进程再次出现；decode 的原 stable_positive 能否同时复现。全 24 案例 / 48 scope 均需重复，以发现其他失败及 decode 不稳定，不能只看唯一失败项。

1. **仅新增一次完整会话 R1**。原轮 R0 永久保留。无自动重试，不预留“多跑到过”为止的轮次。新进程、新目录、新完整日志；不复用旧计时或只补失败样本。
2. 冻结候选 `3c7075a` 的计算源码，运行 HEAD 在执行前登记为当时已提交、已推送且工作区合规的精确提交；原 runner、计时和统计 helper 必须与 `6e64094` 哈希相同。审查新增报告/只读工具不能改变它们。先保存本协议与脚本哈希，再启动，过程中不改协议。
3. 全四负载、0/13/26 层、prefill/decode、block/mlp_bound；各 scope 每侧 warmup=5，8 ABBA 块，每 leg 16 次调用，32 leg，合计 1536 leg、24576 次计时调用。沿用原固定顺序；随机顺序或 BAAB 只能另立诊断，不混入本轮正式复测。
4. 原 finite/tolerance、384 项局部比较、实际入口、完整 Token 前置与冻结实现核对保持不变。decode 原 stable_positive；prefill C≤1.01A；seed=20261101、3000 次配对块 bootstrap、原 MAD 与分位数实现完全不变。
5. 同一设备及 Python/Torch/HIP/DTK/数学设置、TunableOp 关闭、QK/grouped QKV 开启、线程数、模型/tokenizer/权重、native 库身份。保存完整前后环境、动态库哈希及进程日志，除了路径等会话字段外，实质配置须与 R0 相同；差异显式标记，不冒充同环境复测。当前 runner 只比较部分环境字段，因此离线审查还须比较完整 environment，不能仅凭 runner 通过推定全部相同。
6. 预检、身份/环境、运行、局部数值出错：停止并原样归档，标 INCONCLUSIVE 或 NUMERICAL_FAILURE，不补采、不替换。纯性能失败仍按原 runner 完成全部 48 scope；不因早期趋势提前终止。不手动停止一个不利但健康的会话。
7. R0/R1 分别列出全部门槛、每案均值/CI、decode stable_positive、prefill 回退及身份。R1 无论 PASS/FAIL 均保留 R0=FAILURE；不跨轮平均抹平失败，不挑最好一轮，不让历史 decode 替代 R1 decode。
8. 若 R1 PASS，报告“R0 FAILURE / R1 PASS，跨会话结果不一致”，不直接宣称稳定的整体 Gate2 通过，不自动启动 ABBA。再独立审阅身份与全部结果后决定是否接受该新轮作为晋级证据；若需更多诊断，另行预注册，不能自动连续正式复测。若 R1 FAIL，如实维持失败；若 decode 失去 stable_positive，同样如实报告。

以下为已获用户认可的一次完整复测步骤，**本机不执行服务器实验**。本协议和审查材料随本次提交保存；以最终交付的提交号为冻结运行 HEAD，推送成功后才在服务器拉取。原 Gate2 runner 与计算实现保持不变。任何检查/拉取失败均停止，不 reset、stash 或强制覆盖。

```bash
cd /root/progen2-contest
git status
git branch --show-current
git pull --ff-only origin feat/mlp-block-dispatch || exit 1
git log -1 --format='%H %s'
ls -lh tools/run_mlp_dispatch_gate2.py tools/review_mlp_dispatch_gate2.py \
  tools/check_mlp_dispatch_gate2.py \
  reports/mlp-block-dispatch/20261101-175606/artifacts/20261101-175606.raw-results.tar.gz
# 确认处于 feat/mlp-block-dispatch；登记 HEAD，人工确认冻结协议、源码与环境。
python tools/check_mlp_dispatch_gate2.py || exit 1
git diff --check || exit 1
# 上述检查全部通过后才执行；固定本轮独立路径，存在则停止，不改名自动重跑。
mkdir -p results/mlp-dispatch-gate2
RUN=results/mlp-dispatch-gate2/stability-repeat01
test ! -e "$RUN" && test ! -e "$RUN.log" && test ! -e "$RUN.offline-review.json" || exit 1
git rev-parse HEAD
sha256sum tools/run_mlp_dispatch_gate2.py tools/mlp_native_screen.py \
  tools/mlp_native_common.py tools/mlp_dispatch_gate2_common.py
python -u tools/run_mlp_dispatch_gate2.py --out "$RUN" > "$RUN.log" 2>&1
RUN_EXIT=$?
# Gate2 性能失败的退出码 1 是结果，仍归档，不重跑。
python tools/review_mlp_dispatch_gate2.py "$RUN" > "$RUN.offline-review.json" 2>&1
REVIEW_EXIT=$?
echo "runner=$RUN_EXIT reviewer=$REVIEW_EXIT"
cat "$RUN/status.json"
cat "$RUN.offline-review.json"
git status
git rev-parse HEAD
tar -czf "${RUN}.raw-results.tar.gz" "$RUN" "$RUN.log" "$RUN.offline-review.json"
sha256sum "${RUN}.raw-results.tar.gz"
```

原 checker 对完整但失败的 Gate2 返回 1，不等于证据损坏；必须阅读 JSON/日志。若有身份/manifest/统计异常则是复核错误，不能把所有非零退出都解释为预期失败。本段适用于普通 shell，不启用 `set -e`；预检失败须停止，运行结束后仍保留错误证据。

## 11. 若需最小诊断

独立完整复测已有充分理由，不要求先修改算术或包装器。若 R1 仍不一致，可另立非验收诊断：相同 M128 输入和原 MLP 的 A/A 控制、A/C 的 ABBA 与 BAAB 平衡调度，固定预热/样本量并记录 host 与 device event、原始时间戳及设备/外部负载。该诊断更改了设计，不能替代正式 Gate2、不能回写 R0/R1、不能作为择优窗口来源。本轮未编写或执行硬件诊断。

## 12. Q1～Q5 明确答复

- **Q1：同 forward 为什么仍可差超过 1%？** 同代码、参数、输入只约束计算，不约束不同时刻的 host/设备完成墙钟、输出分配与状态。本轮直接证据是差值随块变化、前后程分布不同、绝大部分均值差在尾部等待残差，且位置与变体固定混杂。CPU 抢占、频率、缓存等具体根因仍 UNKNOWN。不是 native/phase dispatch 的直接执行成本。
- **Q2：有确认协议错误吗？** 未发现。固定 ABBA、固定预热和无设备事件是证据边界；不能仅因结果不理想称协议错误。TunableOp 文字记录错误已在本报告纠正。
- **Q3：足以支持独立完整复测吗？** 是，REPEAT_JUSTIFIED。原始配对差值异质、前后程不同且边界很窄，值得检验跨会话稳定性；不证明复测会通过。
- **Q4：新轮 PASS 如何处理？** 并列记录 R0=FAILURE 与 R1=PASS，完整保留两轮原始数据和不同结论，明确跨会话不一致，独立评审后再决定晋级；不覆盖、不平均改判、不无限重跑。
- **Q5：现在能进完整模型 ABBA 吗？** 不能。缺少同一轮全部 24 案例、48 scope 满足原数值与性能条件的可接受 Gate2 证据。历史 TOKEN_PASS 和本轮 decode 局部收益均不能替代这一关；即使只接 decode，prefill fallback 的原门槛也不能删去。

## 13. 新增文件与复现、验证

- `tools/review_mlp_gate2_stability.py`：标准库只读离线分析，拒绝非原包、变更后的原 helper 与重复输出目录。完整临时解包，原 checker、204 Git blob 复核，派生诊断。
- 本报告。
- `docs/analysis/mlp-block-dispatch/stability-review-20261101/GATE2_STABILITY_REVIEW.json`：完整机器结果、来源、精确值、诊断、未决问题与复测计划，含分析脚本 SHA256。
- 同目录 `scope-comparison.csv`（48 项）与 `failed-scope-sequence.csv`（32 条原始 leg 的派生序列表）。

本机复现命令（输出必须是新的目录；现有交付目录不要覆盖）：

```bash
cd /Users/hualaiwu/Documents/progen2_contest
python3 tools/review_mlp_gate2_stability.py \
  data/20261101-181601.raw-results.tar.gz \
  --out /private/tmp/mlp-gate2-stability-independent-review
python3 tools/check_mlp_dispatch_gate2.py
git diff --check
```

本地原完整 checker 返回预期的 GATE2_FAILURE；本地 5 项 Gate2 协议/边界/完整性测试通过。新增诊断的斜率、自相关和相邻对定义以简单已知序列核对；原包与原统计未变。所有验证均为离线复算/本地测试，不是新增 DCU 验收。
