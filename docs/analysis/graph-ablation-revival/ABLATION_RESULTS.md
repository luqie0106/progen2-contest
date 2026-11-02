# 当前执行结果

2026-11-02已回传真实DCU结果，详细审核、原始时延及后续命令见 [REVIEW_20261102.md](REVIEW_20261102.md)。原始解码证据、服务器报告与本地独立复算保存在 [evidence/20261102](evidence/20261102/)。

主判定来源为50a15d6的新版五项screen和独立双Add会话。两轮源码身份、manifest、捕获/生命周期、完整公共Token、原始位模式和编译门通过；公共Token门合计36,864/36,864，正式B1/B8输出138,240/138,240，均含control与重复位置。

| 候选 | 公共Token/捕获/生命周期 | B1 screen降时 | B8 screen降时 | 性能结论 |
|---|---|---:|---:|---|
| no_native_mlp | PASS | -0.2110% | -0.9527% | INCONCLUSIVE |
| no_custom_gelu | PASS | -5.7918% | -7.7276% | INCONCLUSIVE |
| no_joint | PASS | +0.3932% | +2.2839% | INCONCLUSIVE |
| no_expanded | PASS | -3.7753% | -2.8184% | INCONCLUSIVE |
| no_grouped_qkv | PASS | -3.7649% | -5.6729% | INCONCLUSIVE |
| revive_double_add | PASS | +2.7797% | -0.0650% | INCONCLUSIVE |

正数表示B更快。五项B仅关闭一项Decode优化，R1单独添加双Add；所有组保留相同Prefill和729MiB备用QKV。未运行ABBA/四负载重复性能或官方评测；不能把screen方向改称REMOVE_BETTER、KEEP_BETTER或性能候选。

6febb83的两轮旧版输出和样本完整保留，源码/manifest及Token/时延可重算；成功算子位模式缺失，标历史证据，不用于新版数值晋级，也不与新版合并样本。

本轮没有改变推理代码、Profiler、测试器或计时；没有在本机执行DCU。原有九项工具检查与Graph工具回归通过。没有合入integration/main，等待人工评审。
