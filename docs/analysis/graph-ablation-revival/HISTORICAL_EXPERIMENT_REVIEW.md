# 历史未采纳方案复核

审查的是 fetch 后实际远端分支和对应源码/报告，不以分支名称判断启用情况。精确 SHA、原路径及报告快照 SHA256 见 HISTORICAL_SOURCES.json。快照保留历史原文，旧状态由后续复核覆盖时按下面的最新材料判定，不能只读 README 中较早段落。

以下历史环境除明确缺证据外为 BW/gfx936、Torch2.4.1/HIP6.1.25065；均不是本轮新 Graph 性能结果。

| 分支 | 原假设 / 未晋级原因 | 当前 Graph 是否改变主要成本、是否重复 | 分类 / 最小实验决定 |
|---|---|---|---|
| feat/kv-cache-opt | 预分配 KV，消除逐步 cat/分配；历史分支没有本轮 Graph 条件下的独立净收益证据 | 当前 `_allocate/index_copy_` 已提供静态 Decode KV，重新引入旧模型会重复核心收益并改变 Attention/缓存接口 | ALREADY_SUBSUMED；不移植旧模型。它不是独立可关闭开关 |
| exp/kv-rope | 静态 KV 与 RoPE cache 组合；冻结快照显示 kv_static 入口与 kv-cache-opt 同字节 | 当前两种通用资源都已包含；直接移植会重复布局与缓存管理 | ALREADY_SUBSUMED；不做两项同时切换的假消融 |
| feat/fp32-residual-layernorm | 原探索涉及 residual/LN；实际落地仅顺序双 Add。original NaN 位模式失败；nan-right 后续扩展与真实输入通过，但 Eager 调用性能失败 | Graph 消除捕获外 Python 提交/验证开销，可能改变 host 占主导的失败条件；当前仍是两次 Add，没有包含融合核心 | REVIVAL_CANDIDATE，仅 R1 nan-right 双 Add；不移植 LN 融合。源码精确移植，保留两次舍入，独立控制、位模式/目标编译/完整 Token 门后再测试 |
| feat/attention-out-proj-fp32 | 对 out_proj 查询/冻结 native solution。M1/4 严格位门失败；M8 8项通过但与默认同 Kernel；direct 微基准约1.7–4.1us收益被受保护 Module 路由逆转，9325 平均慢2.789us、native Default慢5.197us | Graph 可能消除 Python 路由成本，但不能修复 M1/4 数值。M8 尚未观察到新 Kernel，相同 default 仅换 host 路由的价值已大幅被 Graph 覆盖 | PERFORMANCE_BLOCKED（M8现有实现）；NUMERICAL_BLOCKED（M1/4）。不把“也许 Graph 更快”升级成第二候选；缺新设备实现证据，不扩大搜索 |
| feat/attention-output-projection | 自写64-lane/256-lane FP32 GEMV，避免小 M 原生多 Kernel；正式门12真实样本覆盖，各候选每个样本首比较失败。M8参考9/9位一致仍不能豁免候选失败 | Graph 不改变 GEMV 的乘加/归约顺序。没有可移植的数值 survivor | NUMERICAL_BLOCKED；保留正式 NO-GO，不做模型接入/计时 |
| feat/mlp-native-routing-overhead | 研究 phase/Counter/check/native setup 对 native 收益的侵蚀。最新164536实际局部576/576 allclose通过，但原候选及轻量组未产生可晋级MLP净收益；不是早期报告中的尚未运行 | 当前 `_step` 直接执行预绑定 plan，已经绕过旧 block wrapper、ContextVar、Counter、每 Linear Python route；Graph 又绕过重放时 Python 提交 | ALREADY_SUBSUMED（路由优化核心）；不恢复旧包装。当前 native 算术本身的价值由 A3 单独测试 |
| exp/mlp-fp32-gemm-native | 固定FP32 rocBLAS solutions；原报告 OPERATOR_GAIN_ONLY，MLP/完整模型尚未晋级，不能把局部增益当模型增益 | 六项 decode solution 与 native 引擎后续经 block-dispatch 路径进入当前 Graph；恢复通用路由会重复已纳入工作 | ALREADY_SUBSUMED（当前已纳入的decode plan）。未测 prefill/native routes 为 INSUFFICIENT_EVIDENCE，不顺带扩展 prefill |
| feat/fp32-flash-attention | FP32 online softmax/attention融合；冻结185例在第10例逐元素门失败，9通过175未运行；没有性能测试 | Graph 不修复 scale placement/dot/归约数值问题；当前仍是 math SDPA | NUMERICAL_BLOCKED；不移植、不重设阈值、不计时 |
| feat/hip-graph-decode | 从局部 MLP capture/replay 研究 host成本、fill与数值包络。历史 pilot STOP，后续 Phase2A v3局部PASS；不能只引用较早STOP或把局部PASS说成全模型PASS | 当前已是27层完整step含greedy/state，局部图的主要提交收益已被覆盖；旧数值包络和不同控制条件未被本轮重做 | ALREADY_SUBSUMED（局部Graph核心）。旧局部诊断不再作为独立复活实现；新完整Graph Token成功不改写历史数值结论 |
| codex/attention-rope-layout | RoPE直接产完整head避免两次 cat。历史首次会话有中断/漂移问题，后续262caa9与集成复测保留通过证据 | 当前 joint kernel 复用同一个 full-head rotary body，已经不再回到 rotate-then-cat | ALREADY_SUBSUMED；若关闭 full-head 输出会同时改变布局/拼接，不能冒充 A2 joint 单因素 |
| codex/low-precision-review | FP16/BF16分组件/GEMM收益与生成漂移定位；部分序列/环境证据曾不足且观察到分歧，后续审查不能修复算法数值 | Graph 不将低精度转换为FP32；本任务严格FP32，结构条件先排除 | STRUCTURALLY_INCOMPATIBLE；已有数值问题保留，不放宽规则复活 |
| feat/position-state-cache | 将整数位置 arange 换只读表view，已验证92,160/92,160；B1约1.5%，四负载均值和仅约0.013%，MICROBENCH_GAIN_ONLY | 当前 Decode 已使用设备 position 标量，旋转内核读该标量；没有旧逐Token Python arange。Prefill仍有位置构造，但另改Prefill超出当前Decode单因素范围 | ALREADY_SUBSUMED（Decode）；Prefill机会 INSUFFICIENT_EVIDENCE，不重复模型实验 |
| feat/torch-compile | 降低调度/融合成本；历史支持/重编译/数值边界需要独立身份，不能直接等同HIP Graph | 当前 direct static step 和Graph已移走大部分Python供给；compile可能改变大量融合/算术，无法最小独立复活 | INSUFFICIENT_EVIDENCE；不叠加 compile 与五项消融 |
| feat/rope-expanded-cache / feat/qk-joint-rope / feat/qkv-grouped | 原Eager减少 trig/表扩展、RoPE提交和head重组 | 均为当前 ACTIVE 路径。不是未合并候选，分支名字不能决定是否需“复活” | ALREADY_SUBSUMED；分别纳入 A1/A2/A4 反向消融 |

## 数值、归因与实验成本

只有 R1 同时具备：未被当前Graph涵盖的真实设备工作减少、已存在可最小移植的严格FP32实现、历史失败与Graph可改变的成本有具体联系。该判断为**研究资格**，不是本轮数值/性能通过。

R1 历史 GPU 2→1 Kernel 和 7.20→2.08us 来自单次带Profiler观察；host 37.516→88.070us来自另一个无采集ABBA口径。二者不能相减推导Graph收益，不代表已定位所有开销。新实验不采Profiler，不改既有采集框架/归属统计。

未选中的分支均保留，不做大分支 merge，也不复制整套旧模型。唯一最小移植是 residual kernel 和其保守编译审查函数；A1/A2 仅增加设备位置适配器。其他四项关闭复用当前算子或upstream等价布局。当前实验不存在第二个有充分证据的复活性能候选。
