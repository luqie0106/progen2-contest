# 下一步实验决策

## 优先级

**先B的比赛专用position状态微实验，再决定是否做20候选选择融合；A保留研究方向，暂缓重新开发。两项均没有当前DCU新增收益的Go结论。** 原样移植Anthropic sampler为No-Go；重复开发相同静态KV机制也为No-Go。

| 顺序 | 最小实验 | 进入条件 | 成功/停止标准 |
|---|---|---|---|
| 1 | 当前集成 A/B，仅给B传等价静态position_ids view | 固定SHA；确认forward未消费position值且RoPE offset独立；记录tensor形状/device | arange launch减少、无新增copy/sync、完整四负载token全一致；无采集收益无法重复则停止扩大 |
| 2 | 独立20候选选择链融合 | 第1项分开提交/测试；建立first-index tie、非有限logits及stride契约 | 先选中ID oracle一致，再完整生成一致；收益不足不建设通用sampler框架 |
| 3 | 当前Math SDPA集成动态KV vs 既有静态view机制 | 原版本K/V与更新路径可捕获；明确非连续stride支持与隐式pack证据 | 无新增布局回退且完整生成一致；无采集重复收益才考虑开发/集成 |

这是未来实验设计，本轮未实现、未运行。未提供服务器拉取/执行新脚本命令，因为新运行时实验不存在，报告也未push；不能让服务器拉取一个尚不存在的优化版本。

## 七项决策回答

1. **谁更值得先实验？** B缩小后的整数position候选。依据是当前源码/Trace能证实存在8步8个arange launch，操作与核心FP32无关，验证便宜；不是因为Anthropic exact速度宣传。B的完整外部采样框架并不适用比赛。
2. **各自最小可行实验？** B只传等价位置view；A只把既有static slot/view追加机制与当前dynamic KV配对，不增加多B池、清零、桶策略、强制contiguous或新Attention kernel。每轮只改一个变量。
3. **谁能不改变核心FP32获得潜在收益？** B的位置缓存/选择gather比较可保持原logits和模型运算；A的copy/view本身也可只改placement，但改变stride可能间接改变SDPA内部计算路径，风险更大。均无收益保证。
4. **进入实际开发需要哪些证据？** B需确认arange定位、等价状态和选择边界oracle；A需当前SDPA的非连续K/V及更新→attention完整链证据，区分prefill与decode。先短窗口诊断+无Profiler配对；若可重复改善，再完整四负载反序ABBA。保存真实SHA/源码哈希、命令、环境、完整输出、首次分歧、计时与进程/噪声条件。性能门槛应在采集前确定，以测得噪声和实现维护成本为依据，本报告不编造统一百分比。
5. **何种风险会导致完整Token不一致？** 错误RoPE offset或容量当长度、prefill布局变化触发不同浮点kernel、K/V dtype变换、旧请求历史泄漏、错误B/stride/view别名、最后一步off-by-one；sampler侧包括20候选顺序/并列处理、非有限值规则、token ID映射、EOS提前结束、mask变化及改动logits浮点链。未来若研究随机采样还包括RNG状态/消耗顺序；比赛本身禁止随机采样。
6. **是否足以暂时放弃某方向？** 足以暂时放弃“直接移植完整Sampler Exact”及“以零拷贝新机制名义重做Static KV”；不足以永久否定所有KV方案。历史原生matmul热数据探针不能否定当前Math SDPA或更长历史/新布局的所有潜力。
7. **投入可能显著高于收益吗？** 是。多B静态池/桶/显存淘汰/全套HF采样兼容会引入明显工程成本，比赛相应需求有限；position仅8个小launch的设备累计Duration约17µs/短窗口，收益可能太小。三算子选择每步一次，远少于27层模型工作；没有证据支持先做复杂通用融合。A若保留两次更新提交且无带宽瓶颈证据，重复缓存管理可能低回报。

## 验收顺序与边界

先单负载8 Token诊断（含prefill），避免把Profiler停止/汇总耗时计入推理。保留CPU+DCU事件、原CSV/层级/metadata，按原correlation及partial规则离线检查；不为展示增加推理或强制完整trace。只有未来确需定位更新关键路径时才显式选择相关trace。新的实验如要运行，应另轮在独立实验分支实现并给出完整服务器同步/确认/执行命令。

性能以原Benchmark无Profiler计时与一致率为准，不修改public_test、baseline或计时边界，不把算子累计Duration、CPU scope、自定义idle分区简单相加当端到端收益。当前证据N1约2倍采集扰动尤其需要无采集对照。

本轮复核只证明已保存证据和源码之间的可追溯性，不证明当前服务器设备状态、未来优化效果或官方比赛成绩。当前两项共同结论：**Need More Evidence，尚无默认启用/合入集成分支的依据。**
