# 当前决策与下一步

> 后续服务器证据：`session-83f1hg7s`的A/B完整四负载各4608/4608，micro已完成；A1在预热前停止，尚无端到端成绩。以下首次交付状态保留作历史记录，最新结论与修复见[服务器故障复核](server_session_review.md)。

**当前：NEED_MORE_EVIDENCE。保留独立原型，等待服务器完整生成验收；不合入集成分支、不默认启用。**

## 已有依据

- **Confirmed**：位置值、dtype/device/shape/stride在本地CPU20组测试完全相同；原始小模型16组forward的hidden/KV完全相同；源码变换只涉及两行整数构造。
- **Confirmed**：候选沿用原generate与token选择、RoPE offset、mask、KV、SDPA Math、MLP/GELU，不新增同步。
- **Inferred**：缓存命中可能消除每forward一次arange launch；额外Python函数和view创建可能抵消部分收益。
- **Unknown**：完整四负载候选Token一致率、实际DCU launch变化、微基准收益、正常完整生成收益及测量噪声。
- **Contradicted**：CPU局部通过即可视为比赛验收，或历史arange Duration可直接推算端到端加速。

## 服务器下一步

按RUNBOOK拉取`feat/position-state-cache`。确认无其他正式DCU测试后，运行一次完整流程：实际源码/环境身份 → 位置数值 → A/B四负载完整生成 → 数值gate → 微基准 → 原Benchmark ABBA → 离线summary。Profiler可选，保持8 Token小窗口。

若数值失败，立即停止并交回当轮manifest、日志和outputs.json；先定位最早Token与其有效Position，再在需要时做单独逐层诊断，不调容差或自动换计算路线。若微基准也无收益，或端到端差异长期被噪声覆盖，放弃该候选即可，无需扩展成通用状态管理框架。

本轮没有因原型容易实现就推断它一定值得集成，也没有混入Static KV、Sampler选择融合、Flash Attention或其他新特性。
