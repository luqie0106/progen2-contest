# 项目整体优化空间：远端现状复核

日期：2026-11-03，北京时间。本轮经用户提供的本机 7890 代理成功 fetch GitHub，
核对远端集成及主要新实验分支。集成完整 SHA 为
`73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2`，默认入口是
`submission/solution.py -> long_kv_attention.solution.Solution`。

结论：仍有空间。近期价值最高的是收敛已有按负载候选、解释未修改路径的回退、
验证现成的 fc_out 候选，以及完成独立提交交付。继续增加全局编译开关、
重做旧融合或仅减少 Graph replay 次数，缺少新的收益依据。

本轮只修改此评估文档，没有运行 DCU，也没有重新复核远端报告引用的全部原包。
以下数值来自注明提交的实验记录，不能视为本轮硬件验收；不同对照的百分比不相加。
原工作区存在大量未跟踪实验与报告，本轮保留，不将其混入提交。

## 1. 已集成的结构性优化不能退回

Decode 已包含 FP32、共享 LN 输入的 QKV/fc_in 合并投影、Inductor GEMM、
RoPE 直写静态 KV、custom GELU、native fc_out、跨层 compiled residual/LN、
整步 Graph 及设备端生成状态。capacity288 已有 fused Attention；
B4 capacity544/576 已有 Tile128 长 KV Attention。首 Token 走 Prefill。

因此，“换掉动态 KV”“融合 QKV”“所有层放进一次 Graph”“避免每 Token 回 CPU”
已经不是新的优化点。Prefill 仍有不同的执行路径，但其收益须按完整请求预算判断。
依据：[集成记录](https://github.com/luqie0106/progen2-contest/blob/73327df/docs/FP32_OPTIMIZED_BASELINE.md)。

## 2. 优先收敛已有候选

| 优先级 | 方向 | 已有证据 | 当前缺口 |
|---|---|---|---|
| 1 | 仅 Load2/3 的有效长度 Attention / F168 joined | 最近 scoped 轮相对集成 Load2 降时 12.633723%，Load3 3.922374%；计时 Token 138240/138240 一致 | 全负载仍为 NO_GO_SCOPED；源码路由尚不符合仅 Load2/3 授权 |
| 2 | Load1/4 请求内候选多 Token 验证 | 最新组合快筛相对 Attention-only，Load1 降时 59.3110%，Load4 54.9443% | Load3 回退 2.7183%，组合为 NO_GAIN；未进入确认与正式 ABBA |
| 3 | fc_out bias epilogue | 已有完整独立候选与 27 层轮转测量方案 | 当前远端记录为 INCONCLUSIVE，待 gfx936 执行 |
| 4 | 最终提交依赖闭包与离线构建 | 当前 submission 只是重导出多个仓库顶层包 | 单独压缩现有 submission 不足以交付；报告与对应完整日志也须收敛 |

### Load2/3：先使实现符合范围，再验证新候选

`exp/load23-scoped-premerge@bb6274b` 已记录用户限定：只允许 Load2/3 合入，
Load1/4 保留现集成。但该分支 `load23_scoped/config.py` 仍包含
`(8,288), (4,544), (4,576)`，最后一项会把 Load4 纳入新 joined 路径。
不能把该分支原样合入集成。

最小后续修改是收窄 joined 范围，并同时检查 Attention 分派，确保 Load1/4
都保持现集成路径；不能只删 joined 的一个配置后便宣称整个路由已符合授权。
在捕获前观察实际 bound method 和 Graph 路由，补本次分派相关检查。
已有未变化算子的数值及编译证据可以复用，新候选仍须通过适用的完整 Token、
Graph/KV、连续请求和预先冻结的性能门槛。失败保留，不改写旧 NO_GO。

依据：[有限合并决策及结果](https://github.com/luqie0106/progen2-contest/blob/bb6274b/load23/MERGE_SCOPE_DECISION.md)、
[现行候选边界](https://github.com/luqie0106/progen2-contest/blob/bb6274b/load23/SCOPED_PREMERGE.md)。

### Load1/4：收益信号大，先解决组合验收缺口

这条路线减少真实串行目标模型执行轮数，区别于展开 K 次单步 Graph。
最新组合中 Load1 约 25 轮、平均推进 10.2 Token；Load4 约 4 轮、
平均推进 15.75 Token。候选来自当前请求历史，仍由完整模型验证。

不过未修改 Load3 的完整请求出现回退，不能用四负载耗时和下降 15.7544%
覆盖失败。远端已准备同实例、同权重、同 Graph 的 A/B/B/A 分派诊断；
先使用该诊断区分可测路由开销与跨进程差异，不能凭路径相同就将回退判为噪声。
诊断不等于正式确认，也不能通过重跑择优消除原失败。

依据：[最新组合结果](https://github.com/luqie0106/progen2-contest/blob/e294ab1/load14_multi_token_attention/RESULT_20261103.md)。

### fc_out：剩余独立内核候选，收益未测

当前实现先初始化 bias，再调用 native rocBLAS beta=1。独立候选将 bias 放入
FP32 GEMM epilogue，保持原权重布局；不是再做一次 joined GEMM 优化。
已有方案使用全部 27 层真实权重轮转，避免只重复热缓存的第 0 层。

接下来应先核查数值、重复性、实际融合后的设备节点及轮转区域时间；局部通过后
才进入完整生成。bias 顺序和归约变化可能改变 FP32 输出，不能继承 Token 验收。
依据：[待执行方案](https://github.com/luqie0106/progen2-contest/blob/454c630/fc_out_bias_epilogue/README.md)。

## 3. 中期空间与停止重复的方向

- **Load2/3 的多 Token 方案**：固定 Graph 桶已比其自适应前驱更快，仍比集成
  回退 125.248% / 12.280%。最慢行推进不足仍在；请求内历史转移缓存已有新筛选
  `da571c2`，待结果。不要再把“加 Graph”当作尚未尝试的新方案。
- **浅层 early-exit draft**：既定 Gate 0 候选集合为空，记录 NO_GAIN；没有
  Gate 1 成本测量。不继续扩成完整系统，也不宣称已证明所有自推测方案无效。
- **同卡并行**：Block 的 Attention/MLP 分支，或不同接受率的请求行组，有探索
  设备重叠的可能。先验证 HIP Graph/stream 的正确依赖与同工作量关键路径，
  再决定是否实现；共享带宽/CU 竞争可能抵消收益。目前不能量化收益上限。
- **Prefill**：此前整段 compile 的既定结果为 NO_GAIN。若做新方案，应先确认
  当前 Load4 的 Prefill 预算，再只选共享投影或多 query Attention 一个改动。
- **现有失败路线**：persistent P80、统一 K 多 Token、旧 out_proj 参数枚举、
  低精度直接替换、单纯 K-token replay 展开，不因改名而重新获得晋级资格。

依据：[多 Token 最新分支说明](https://github.com/luqie0106/progen2-contest/blob/da571c2/multi_token_verification/README.md)、
[early-exit 实测](https://github.com/luqie0106/progen2-contest/blob/cfd8d60/docs/analysis/early-exit-draft/early-exit-review.md)。

## 4. 工程与交付同样需要收敛

官方每项负载分别占 10 分性能分；四负载耗时和不是正式得分，也不能预测其他队伍
最快耗时。优先顺序应同时考虑各负载收益、数值/回退风险及剩余交付成本。

最终提交只允许一个顶层 submission，必须包含全部自有依赖源码及必要构建脚本，
不得依赖仓库其余实验目录，也不能直接把禁止提交的 baseline 整目录塞入包内。
应逐个核查真实导入依赖，组织必需源码并记录与已验收计算源码的对应关系；随后
在不含原仓库的环境检查导入/离线构建。计算实现没有变化且仍有效的硬件证据
可以复用；导入与构建检查不能冒充打包版本 DCU 验收。

报告、原始 JSON、完整 baseline/submission 日志须对应最终代码，不能按负载
拼接各轮最佳结果。缺失材料应明确记录。依据：
[提交要求](https://github.com/luqie0106/progen2-contest/blob/73327df/docs/SUBMISSION.md)。

建议执行顺序：收窄并验证 Load2/3 范围 → 消除 Load1/4 组合验收缺口 →
验证现成 fc_out 候选；提交依赖与报告准备同步进行。前两项是已有证据的收敛，
第三项是待测新收益。当前没有依据给出整个项目“还可快多少”的单一百分比。
