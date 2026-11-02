# 逐 Load 研究性分析

本轮 ABBA 尚未执行，以下数据全部 NOT_VERIFIED，不填入 screen 数据。研究标签只表达缺少本轮证据，不能用于晋级。

| 候选 | Load | A1/B1/B2/A2均值 | 两镜像改善/合计改善 | 各阶段及合计A/B CV/范围 | 全样本分离 | 原协议判定 | 研究标签 |
|---|---|---|---|---|---|---|---|
| revive_double_add | B1/L32/G256 | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | LOAD_INCONCLUSIVE |
| revive_double_add | B8/L32/G256 | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | LOAD_INCONCLUSIVE |
| no_joint | B1/L32/G256 | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | LOAD_INCONCLUSIVE |
| no_joint | B8/L32/G256 | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | NOT_VERIFIED | LOAD_INCONCLUSIVE |

取得本轮原始数据后逐个使用全部五样本：镜像改善=100*(1-mean(Bi)/mean(Ai))；合计用全部十个 B 对十个 A；CV 为样本标准差/均值，范围为 min/max。原 classify 不变：严格 >1%、两镜像方向正向且所有样本严格分离。正向满足时研究标签 LOAD_POSITIVE_SCREENED，反向对称满足时 LOAD_NEGATIVE_SCREENED，其余 LOAD_INCONCLUSIVE。统一候选必须两负载都通过；研究标签不是额外晋级入口。

revive_double_add 与 no_joint 最终决策均 INCONCLUSIVE（缺少本轮独立 ABBA），不是已运行但无收益。不能对负载差异是否超过本轮波动给出结论。
