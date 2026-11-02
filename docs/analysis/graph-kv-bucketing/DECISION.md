# 决策：HOLD_AT_PHASE1

已证实固定容量 SDPA 输入包含大量语义无效 KV：长生成负载平均47.06%。
尚未证实这些无效长度造成显著的真实设备耗时，也没有可靠的完整 Graph SDPA 时间占比。
因此不进入两档实现，不宣称分桶可降低完整生成耗时。

已从真实测量提交2a0b0bd创建独立 worktree 和指定分支，保留原推理实现及官方计时逻辑。
本地只有 CPU PyTorch；独立设备采集入口已准备，需真实 HIP 结果才能完成第一阶段成本判断。
下一步是采集并审阅 full replay Trace 与长度组件成本，再决定实现或停止。
两档长度模型最多减少23.575%的 Attention 长度工作量，而不是全部 Attention 成本。
如果 Attention 只有10%，两档理想 Decode 降时约2.36%，实际完整生成可能更低。

本轮代码单独提交至 feat/graph-kv-bucketing，不合并 integration/main。阶段二、三均未完成，不能把本目录视为优化验收通过。
