# 性能证据与待测项

## 最终正式复测：B4通过，B1失败，通用方案NO_GO

测量提交2d3fa93，协议formal：ABBA+BAAB八独立串行进程，每进程3预热/5测量，未删样本。
原包SHA256：095114443f5f4feeb2126e1503d00939dcc6a8b0c33a1be45d715d07f1344f7b。
关键执行源码哈希与Git匹配，完整Token、设备状态、样本及均值已离线重算。
证据：`evidence/graph-kv-formal-20261102T114859Z/`及同名外层.log。

| 负载 | A固定图均值秒 | B两档均值秒 | 均值降时 | 四对进程均正向 | 所有B样本快于所有A | 冻结判定 |
|---|---:|---:|---:|---|---|---|
| B4/P32/G512 | 4.744982 | 4.565385 | 3.78498% | 是 | 是 | PASS |
| B1/P32/G256 | 1.940093 | 1.919558 | 1.05844% | 否 | 否 | FAIL |
| B8/P32/G256 | 未测 | 未测 | — | — | — | 按协议停止 |
| B4/P512/G64 | 未测 | 未测 | — | — | — | 按协议停止 |

B4四对降时：3.20177%、5.02962%、3.44554%、3.46006%。最慢B 4.609347秒仍快于最快A 4.661826秒。
B1四对降时：-0.25829%、1.61265%、3.39971%、-0.58443%。最慢B 1.958050秒、最快A 1.868846秒，样本重叠。
B1不能用总平均1.06%的改善掩盖两对进程变慢；不将其描述为稳定加速或确定退化，根因未定位。
B4 reserved峰值A/B为3880/3902MiB，B1为3128/3130MiB；allocated均只增加512字节，未触发内存门槛。
B4短/长容量288/544，使用256/255步、切换1次；B1为160/288，使用128/127步、切换1次。
正式样本capture增量均0；完整数值门槛与本轮全部计时输出一致。

结果文件complete.json为NO_GO、退出码1属于冻结性能门槛触发，非Token错误或Graph崩溃。
用户授权的“正向才合并”条件未满足，不合并当前通用方案，也不自动改成仅B4分流方案。
没有追加正式负载或调参；以下旧快筛结论是历史记录，整体阶段结论由本节及DECISION.md取代。


## 最新结论：两档真实BW完整生成快筛有正向信号

测量HEAD `c803bd155bee56472650ef82dd94d93aae752129`，工作区干净。
原包SHA256 `55ccbb0ee4a90ce8d73dd653eed2d5f82c1d072a85aea6ee6339e4c10728467e`。
证据：`evidence/graph-kv-quick-20261102T112822Z/`，外层完整日志同名.log。
关键执行源码与Git测量提交匹配；中位数/均值及完整输出已离线复核。

| 独立进程 | 实现 | 两次完整生成秒 | 均值秒 | reserved峰值MiB |
|---|---|---|---:|---:|
| 1 A | 固定544 | 4.767171, 4.769438 | 4.768304 | 3880 |
| 2 B | 两档288/544 | 4.603902, 4.599732 | 4.601817 | 3902 |
| 3 A | 固定544 | 4.740017, 4.738649 | 4.739333 | 3880 |
| 4 B | 两档288/544 | 4.615144, 4.611974 | 4.613559 | 3902 |

A平均4.753818秒，B平均4.607688秒，完整生成降时3.07396%，节省0.146130秒。
两对进程均值分别降时3.49154%、2.65383%。所有B样本快于所有A样本；未删异常值或取单次最好成绩。
本轮是1预热/2测量的轻量A/B/A/B快筛，不是冻结正式ABBA，不外推其他负载。
硬件BW gfx936、Torch2.4.1、HIP6.1.25065、严格FP32、TunableOp关闭。

| 两档指标（B4/P32/G512） | 结果 |
|---|---|
| 短/长容量 | 288 / 544 |
| 实际有效KV范围 | 短33–288，长289–543 |
| 短/长Replay步数 | 256 / 255；另1个Token由Prefill产生 |
| Graph切换次数 | 1 |
| Capture总数 / 正式样本Capture增量 | 2 / 0 |
| 两进程短图Capture方法秒 | 3.144521 / 3.146410 |
| 两进程长图Capture方法秒 | 0.230104 / 0.235624 |
| 两图Capture方法合计秒 | 3.374694 / 3.382101 |
| 固定图Capture方法秒 | 3.136964 / 3.226544 |
| allocated峰值A/B MiB | 3751.155273 / 3751.155762 |
| reserved峰值A/B MiB | 3880 / 3902（增加22） |
| 正式生成Token一致率 | 100% |

Capture方法时间包含内部dummy预热和清理，不能解释为纯capture API耗时。
正式计时保持reset在外，真实Prefill、KV复制、Decode及输出转换在完整generate内。
仅切换图不复制KV；同形状54个KV指针稳定；counter/position/visible及输出推进正确。
没有新的bucket Profiler API Trace，Graph验收证据为源码、Replay调用、设备状态及完整Token；不宣称底层API计数验证。
冷Capture额外成本未由本快筛抵销或排除；结果适用于已准备Graph的计时样本，不能宣称冷调用也更快。

阶段结论：技术QUICK_POSITIVE_SIGNAL，采用BLOCKED_PENDING_OFFICIAL_MULTI_GRAPH_PERMISSION。
按新prompt不自动运行正式ABBA或其余三负载。共享设备其他用户是否干扰不可由本包独立核实。
没有保存logits，不能宣称逐位浮点等价或ULP门槛通过。以下为之前阶段的历史记录。


> 2026-11-02新任务调整：默认只做缺失的真实BW数值/Token验证及B4完整生成快筛。
> 不自动正式ABBA、不自动扩展其他负载。原八进程正式协议及标准保留为--protocol formal。
> 以下已完成实验数据不变，旧阶段后续计划被本段及DECISION.md取代。
> 多Graph捕获/跨请求复用许可未专项确认，采用结论BLOCKED；硬件待测状态READY_FOR_DCU。

## 最新：v2四进程真实复测与两档原型

测量提交bb7543b，工作区干净。证据位于`evidence/graph-kv-repeat-20261102T101744Z/`。
测量源码哈希与Git内容一致，组件中位数及比例独立重算通过。完整输出8192/8192逐字符一致。
FP32最高精度、TunableOp关闭、capture总数1/增量0、511次replay已核对。

| 进程 | 完整生成秒（各1次） | 544组件毫秒 | 288组件毫秒 | Attention估计占比 | 两档Decode降时估计 |
|---|---:|---:|---:|---:|---:|
| 1 forward | 4.638069 | 2.794373 | 2.265125 | 30.3865% | 2.8832% |
| 2 reverse | 4.791226 | 2.809922 | 2.262393 | 30.1871% | 2.9468% |
| 3 reverse | 4.781693 | 2.800216 | 2.255660 | 30.2262% | 2.9448% |
| 4 forward | 4.771603 | 2.798197 | 2.259954 | 30.2078% | 2.9110% |

四进程均支持288组件更便宜；预计两档节省0.1355–0.1402秒。这仍是共享合成Q的独立组件估计，
不是原Graph内精确归因或实际分桶完整生成收益。以下旧阶段的待测描述保留为历史记录。

独立SDPA Trace中的kernel External id均唯一对应CPU ATen事件，无缺失/歧义。
543与544均有54条关联aten::mul的设备活动：543为27条generic及27条vectorized，544为54条vectorized。
四进程543的mul累计设备时长为1321.920、1320.959、1314.560、1314.559微秒；
544为687.839、731.840、691.520、929.120微秒。双方BMM均约1208–1221微秒，差异很小。
因此mul路径解释了本轮组件Trace中543慢于544的主要差额，GEMM不是主要差额来源。
完整容量KV连续而前缀view非连续，与观察相符；未记录mul输入shape，不能进一步确定具体哪个输入触发分派。
累计设备活动时长不能直接当作Graph墙钟归因。

第一阶段通过成本证据门槛，进入两档原型，未增加Attention kernel。
入口`graph_kv_bucketing/solution.py`共享同一KV地址，短长图分别持有logits与private pool。
驱动`tools/run_graph_kv_buckets.py`先完整四负载Token及同形状不同内容A/B/A验证，任何差异立即停止。
随后仅先测试B4/P32/G512：ABBA+BAAB八个独立进程，每进程3预热/5测量，保留所有样本。
门槛为四对进程均值更快且B全部样本低于A全部样本；未通过即停止，不放宽阈值或删除异常值。
通过后才继续其他三负载。额外allocated超过512MiB或reserved超过1GiB时停止。
原型仅通过本地语法和入口检查，两档DCU数值/性能均待测，尚无稳定完整生成收益结论。


当前固定容量 Attention 占完整 Decode 的精确时间比例：**未知**；首轮独立组件估计为29.36%，详见下节。
已有真实完整 Graph 验收没有 hipGraphLaunch profiler trace 或 SDPA 设备归因。
历史 C 路径 B4/P32/G512 完整生成均值4.673819秒，但不能从这个值反推 Attention 占比。
不能把旧 eager Attention 模块（含 QKV/out_proj）占比当作完整 Graph 的 SDPA 占比。

首次目标设备采集已完成；capture-only 时间仍未测。
源码容量及有效长度见 DESIGN.md；拟议短/长档尚未 capture 或 replay。

## 2026-11-02 首轮真实 DCU 结果

原包 `graph-kv-phase1-20261102T090536Z.tar.gz`，SHA256
`8c3ef196b8a8c496e48fe733ffcf5fb3e5b2c018c9a477d62c323c8892f0f747`。
解压原始文件及离线复算保存在 `evidence/graph-kv-phase1-20261102T090536Z/`。
被测 Graph 源码 SHA256 与冻结提交 Git blob 相符。

| 项目 | 实测 |
|---|---:|
| B/P/G | 4/32/512 |
| 完整生成（单次，秒） | 4.774703 |
| 完整 replay 每 Token 中位数（毫秒，9组） | 9.264411 |
| 27层独立 SDPA Graph，长度33（毫秒） | 1.205855 |
| 同上，长度288 | 2.261976 |
| 同上，长度543 | 3.376117 |
| 同上，长度544 | 2.720194 |
| 组件估计占比：2.720194 / 9.264411 | 29.3618% |
| 峰值 allocated（MiB） | 3751.155 |
| Capture总数 / 正式生成增量 | 1 / 0 |
| Decode replay数 | 511 |
| 预热含Capture及生成（秒） | 7.869626 |

worker报告完整公共输出匹配，100%；未保存输出字符串，无法离线重新比较2048个位置。
Trace实际观察到8次hipGraphLaunch、16次hipLaunchKernel及5296条kernel活动，支持真实replay发生。
Trace只包含16条CPU fill_事件，缺少图内SDPA CPU范围；不能通过名字或执行顺序猜测完整SDPA归因。
累计kernel时长72.944925毫秒也不能直接当作完整设备墙钟或Attention时长。

按组件实测差值，288/544两档预计节省
`256*(2.720194-2.261976)ms = 0.117304秒`，约Decode的2.478%、本次完整生成的2.457%。
该模型尚未扣除额外capture、图选择和pool成本，不能视为实际分桶收益。
长度543比544慢约24.1%，33的9组数据也存在明显前后变化；可能有实现分派、频率或缓存等影响，原因未定位。
目前只有一个进程，按长度升序采集，长度与采集时点混杂；尚不能证明稳定性能。
下一步先做独立进程复采，并交换长度测量顺序，确认288与544的差值及占比范围，再决定是否值得实施原型。

## 继续审计：组件模型修正与复测协议 v2

首轮工具在每个组件图内27次调用都传入第0层K/V，完整Graph则访问27层不同缓存。
这会改变缓存驻留及带宽行为。因此29.36%与2.48%保留为首轮粗估，不作为实现门槛的最终证据。
现有Trace缺少图内SDPA范围，不能离线定位543/544差异的根因；没有证据支持把差异归因于某个具体GEMM kernel。

v2 `audit_graph_kv_cost.py`：

- 27次组件SDPA分别读取27层真实KV，保留长容量前缀view的stride，仍使用合成共享Q，故仍为估计。
- 持有每档graph的K/V view、mask及输出引用，防止静态地址对应内存在重放前释放。
- 所有Capture与Profiler先完成，再按回合交错测33/288/543/544，各档重放预热10次。
- 九回合中每回合穿插完整511步Decode设备计时；每回合反转组件长度顺序。
- 每档额外保存带真实CPU/设备关联的独立eager SDPA Trace，供比较GEMM分派及kernel结构。
- 保存实际完整输出，计时范围外检查参考字符串；可离线重新比较2048位置。
- 单独记录完整Graph `_capture`方法耗时，包含其内部预热/清理；不是仅底层capture API时间。
- 检查严格FP32与TunableOp状态，记录运行环境，不静默调整或回退。

`run_graph_kv_cost_repeat.py` 顺序启动四个独立HIP进程，首回合顺序为正/反/反/正。
这不是并行推理，不把不同Token并行化。每进程源码、全日志、完整生成时间、组件样本均保存；任一失败立即停止。
这是组件稳定性筛选，不是固定容量/两档生成性能ABBA；分桶仍未实现。
首轮原始文件保持不变。v2仅通过本地语法与命令入口检查，真实硬件验证待执行。

## 第一阶段采集入口

`tools/audit_graph_kv_cost.py` 不修改模型实现或官方计时器。
先完整生成并核对公共字符串，失败立即退出；保存 full replay Trace 和设备 Event 时间。
另行测量27次 math SDPA 的独立 Graph，保留实际 KV 前缀 view stride，比较不同长度成本。
其与 full replay 的比例仅是组件成本估计，不是原 Graph 内准确归因；合成数据/独立调用不能证明真实时间占比。
检查 Trace 中实际设备 kernel 及其关联，无法归因时保留 unknown，不凭 kernel 名称猜测。
warmup_including_capture_s 包含预热与生成，不冒充 capture-only 时间。
该入口不提供分桶性能结论；不能把一次结果或短窗口 Trace 当作完整 Benchmark。

本地检查：语法编译及 --help；真实 HIP 运行待服务器执行。
代码通过 feat/graph-kv-bucketing 分支交付。在已配置好冻结 native 扩展及权重的服务器运行：

```bash
cd /root/progen2-contest
git status
git branch --show-current
git fetch origin
# 从本轮审计分支创建独立 worktree：
git worktree add -b feat/graph-kv-bucketing-local ../graph-kv-bucketing origin/feat/graph-kv-bucketing
cd ../graph-kv-bucketing
git merge-base --is-ancestor 2a0b0bde8c0f9570660aabe53e23fba58cd7a425 HEAD
ls -lh tools/audit_graph_kv_cost.py full_step_graph/solution.py
python check_environment.py --full-hash
python -u tools/audit_graph_kv_cost.py --model-dir progen2/checkpoints/progen2-medium --tokenizer progen2/tokenizer.json --out results/graph-kv-phase1-run1
```

输出目录必须是本轮新目录，不覆盖旧记录。目标 gfx936 环境沿用冻结 native solutions，禁止计时期间构建。
需要回传 audit.json、完整日志和 full-replay-trace.json；不能只给截图或最优数字。

## 后续正式协议（仅第一阶段通过后执行）

先 Token 门槛，再 B4/P32/G512，最后 B1/P32/G256、B8/P32/G256、B4/P512/G64。
固定容量 A / 两档 B 使用独立进程 ABBA，再独立 BAAB；同权重、环境、预热次数及完整 generate 计时范围。
保存所有轮次、进程状态、源码哈希和输出；比较进程均值及配对方向、波动，禁止挑单次最好结果。
每轮保存各档容量、有效长度范围、Token 数、capture次数/单独耗时、切换次数、峰值 allocated/reserved、完整耗时及Token一致率。
冷 capture 与预热后正式计时分开报告，正式计时 capture 增量应为0；首次调用仍不得移出 generate 计时范围。
若任一数值/状态失败、收益被额外成本抵消、完整生成无稳定收益或显存成本不可接受，停止。
