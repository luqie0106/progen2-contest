# Position State Cache 独立实验

日期：2026-11-01。当前判断：**MICROBENCH_GAIN_ONLY，暂不合并**。

最新回传`session-1p01qmt3`完整完成：80次正式测量共92160/92160个Token位置一致；B1快约1.50%，其他负载混合，四负载均值之和仅下降0.013%。详见[第二轮DCU复核](benchmark_review.md)。首轮A1配置比较故障保留为历史记录。

## 任务 A：Anthropic 审查报告

- 本地 `analysis/anthropic-progen2-review` = `4327624942f4d70f9a2a7cea0302e626bb85e61e`。
- 已执行普通push，`git ls-remote`确认远端同名分支为同一SHA。
- 该提交仅含审查目录七个文件；`75a31170fdda26bc17af6183159d1cdbf0ef3204`仍为祖先，没有重写历史或强制推送。
- 报告位于该分支的 `reports/anthropic-progen2-review/`；[已推送的审查入口](https://github.com/luqie0106/progen2-contest/blob/4327624942f4d70f9a2a7cea0302e626bb85e61e/reports/anthropic-progen2-review/README.md)。本实验分支从集成基线创建，没有复制审查分支提交。

## 任务 B：源码与当前结果

| 项目 | 实际状态 |
|---|---|
| 分支 | `feat/position-state-cache`，无额外worktree |
| 固定基线 | `integration/fp32-optimized@8a0d526b5f7ce49a30736d05c841aee093e30c01`；创建前本地与远端一致 |
| 原型提交 | `b7a4ccf720f76be284a63703f713b6bf9cd10bab` |
| 测试/工具提交 | `9459822b154ff108bbf188a718993f1a5770d94d` |
| 运行时变化 | 新增独立作品入口，只把模型实例的整数position构造替换为只读表view |
| 核心FP32 | AST核对证明位置构造块外节点保持相同；generate、RoPE、Attention、KV、MLP及原始文件不变 |
| 本地数值 | Torch2.4.1 CPU：20组位置测试及16组原始小模型forward严格逐元素相同 |
| 完整四负载生成 | **已回传验证**：第二轮e34c174：数值A/B各4608/4608，正式80次共92160/92160 |
| 微基准 / 完整Benchmark | 第二轮micro及完整ABBA均完成；总体几乎持平，仅B1两组都改善 |
| 分支交付 | 用户后续要求直接通过分支交付，不制作离线包；正常push，不合并到集成分支 |

本地开始时工作区干净，位于队友Flash分支`bec5c98f2cb5056204523639f5343c1c1920ae43`；只从已确认集成基线创建新分支，未更改队友提交、main或baseline。报告审查分支push先于本实验所有改动。

证据等级：**Confirmed**=源码/本轮实际测试/可追溯产物支持；**Inferred**=推导尚未硬件验证；**Unknown**=缺证据；**Contradicted**=可靠证据与假设相反。CPU小模型通过不等于真实DCU完整生成通过。

## 报告及复现

- [实现路径和生命周期](implementation_review.md)
- [数值验证与未完成项](numerical_validation.md)
- [性能证据边界和测量方案](performance_validation.md)
- [下一步决策](next_decision.md)
- [服务器拉取、运行及结果交付命令](RUNBOOK.md)
- 本轮原始本地结果：[local_numerical.json](local_numerical.json)、[local_check.txt](local_check.txt)、[workflow_check.txt](workflow_check.txt)。

服务器运行器先执行位置验证、A/B四负载完整生成与公开参考比较，再允许微基准及原Benchmark ABBA；任一差异立即停。默认不导出Trace，`--profile`启用原有8 Token CPU+DCU模块报告，`--trace`才显式导出Trace。报告不把尚未执行的工具视为已验证的DCU采集。
