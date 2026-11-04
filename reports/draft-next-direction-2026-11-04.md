# Draft 下一步筛查与规则边界

2026-11-04 的历史 Draft、四层 Draft 和简化 Jacobi 探针均未提供真实正向性能。
各自的范围、原始证据和局限分别见 `multi_token_verification/BACKOFF_CURRENT_SCREEN.md`、
`multi_token_verification/LAYER_DRAFT_SCREEN.md`（在四层实验分支）和
`multi_token_verification/JACOBI_PROBE.md`。它们不证明所有 Draft 均无效。

## 四层实验的比赛规则边界

`docs/SUBMISSION.md` 第 5 节明确禁止删层、改变层数、训练额外 Draft 模型或
引入其他模型权重。四层实验从已有权重抽取层作为候选生成器，完整目标仍参与验证；
规则是否允许这种仅在 Draft 内部删层的做法，仓库文字没有给出明确例外。因此它只能
作为研究性证据，不能称为已确认可提交方案，也不应将其 Token 完全一致解释为比赛
合规证明。之前若将其称为已确认合法，应以本说明修正。

## 无新权重的其他思路

[RACER](https://aclanthology.org/2026.findings-acl.998/) 研究复用已计算 logits
构建候选树，也结合历史检索；其论文实验是其他语言模型和任务，不代表本模型收益。
对于本项目固定贪心、且只取一个候选的特例，如果直接对上一步的同一 logits 取
argmax，会得到刚确认的那个 Token，等价于重复最后字符。已保存的 Jacobi 同起点
离线对照已经覆盖这个单候选特例；不能把它冒充新的模型信号。

RACER 的 copy-logit/tree 部分则使用不同机制：复用以前计算的 logits 并展开多个
分支，而不仅是重复最后字符。但当前探针只保存各位置 argmax，不保存完整 logits；
已有证据无法重建其候选质量、低重复行推进或计时成本。完整方法还涉及历史检索和
分支验证，与当前不扩建历史 Draft、无正向真实 Draft 前不优化宽验证的优先级不符，
故不以论文结果或本次离线对照作为启动完整实现的证据。

[SRSD](https://aclanthology.org/2026.findings-emnlp.40/) 使用本次上下文的中间层
表示检索相似历史位置，并联合验证候选树；无需外部权重，但依赖历史检索及树验证。
公开数据没有保存其所需隐藏状态，论文任务及模型也与 ProGen2/DCU 不同。它是待证实
的研究方向，不能据此断言低重复蛋白质行存在可复用信号或直接推断成本。

可执行决策：维持现有 integration，不扩展已失败的历史策略、四层 Draft 或简化
Jacobi；不将 Oracle 归为实际成绩。后续仅在找到规则允许的新候选信号，并能在真实
DCU 上同时测候选生成、同步、验证和最慢行完整成本时，启动新的预设门槛实验。
