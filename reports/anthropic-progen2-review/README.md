# Anthropic ProGen2 P0 专项源码审查

审查日期：2026-11-01。仅审查 Static KV 与 Sampler Exact；未运行模型、DCU、Benchmark，未下载权重、安装环境或修改运行时代码。外部仓库以只读源码方式使用。

## 仓库身份与范围

| 项目 | 本轮实际身份 |
|---|---|
| 比赛仓库 | `/Users/hualaiwu/Documents/progen2_contest` |
| 开始状态 | `feat/fp32-flash-attention@ab1cdc31fc7a4e45cd6c0d6759a0bee09ce16d83`，首次 status clean |
| 审查基线 | 本地 `integration/fp32-optimized@8a0d526b5f7ce49a30736d05c841aee093e30c01` |
| 分支 | 从上述基线创建 `analysis/anthropic-progen2-review`；未创建 worktree |
| 并发变化 | 切换时出现另一任务暂存的 `reports/fp32-flash-attention/numerical_failure.md`，随后被外部操作提交为 `75a31170fdda26bc17af6183159d1cdbf0ef3204`；本轮保留该提交，未清理、暂存或代为提交它 |
| Anthropic 仓库 | `/Users/hualaiwu/Documents/uplifting-biomolecular-modeling`，此前不存在，按授权 clone |
| 外部远端 | `https://github.com/anthropics/uplifting-biomolecular-modeling.git` |
| 外部审查 HEAD | `f4f62fa6592ae4938d49b1757bea0cfeff9f468e`，clone 后工作区 clean |

运行时代码比较以 `8a0d526` 为准；当前可追溯的集成性能证据实际运行于 `11e27f85bf3e64202c0e3772bf19571eae762a28`。后续归档提交不能改写历史运行身份。

## 主要判断

| 方向 | 判断 | 依据 |
|---|---|---|
| P0-A Static KV | **Need More Evidence**；直接照搬 Anthropic 方案为 **No-Go** | 两者都是 `[B,H,C,D]` 静态槽、两次追加 copy、有效前缀 view、prefill 使用原张量。没有发现 Anthropic 消除逐层更新 launch 的独有机制；它还逐步创建 slice view |
| P0-B Sampler Exact | 原样移植 **No-Go**；比赛专用整数状态微实验 **Need More Evidence** | 比赛已绕开 HF generate，无随机采样、EOS bookkeeping 或 Padding Mask 更新。仍有每步 position arange 及三次 token 选择算子，存在小规模可检验候选 |
| 下一步优先级 | **B 的 position 状态微实验先于 A 的重做** | 整数位置缓存无需改变核心 FP32 计算，成本低；不能据此承诺显著收益 |

Static KV 历史无稳定收益只能得到**部分机制解释**：减少历史搬运字节，但 steady decode 每层两次更新提交仍保留。完整关键路径根因 **Unknown**；“当前 KV 被额外 contiguous 拷贝拖慢”与已有原始布局探针不符。

Sampler Exact 的大部分优化对象在比赛中不存在。明确可利用的机会是“存在可减少的整数状态操作”，并非“已有明确端到端性能收益”。

## 文件与复核

- [Static KV 详细审查](static_kv_review.md)
- [Sampler Exact 详细审查](sampler_exact_review.md)
- [证据索引](evidence_index.md)
- [下一步决策](next_experiment_decision.md)
- [只读离线复核脚本](audit_evidence.py) 与 [本轮复核结果](offline_audit.json)

证据等级：`Confirmed`=源码、测试代码或保存的直接证据支持；`Inferred`=有明确推导但未直接测试；`Unknown`=证据不足；`Contradicted`=可靠证据与假设冲突。源码证明某操作存在不等于证明它是瓶颈；测试代码存在不等于本轮执行或 DCU 验收通过。

本地运行 `python3 reports/anthropic-progen2-review/audit_evidence.py` 通过：两份当前集成 Trace 读取、四份历史 CSV 哈希及全部已存算子计数核对、24组布局与原 result.json 对照、两历史提交 KV 源码逐字节相同。脚本不导入 torch、不执行推理、不解包覆盖原文件。本轮未重算历史布局探针的全部时间统计，也未重新执行外部仓库测试。

本轮提交只包含本目录。无自动 push 或 merge；远端尚无本次审查报告。
