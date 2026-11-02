# 执行结果与证据边界

日期：2026-11-02。当前阶段为代码交付，真实服务器结果尚未回传。**没有本轮新增DCU数据、性能候选、收益结论或合并建议。**

| 项目 | 实际完成 | 不可据此声称 |
|---|---|---|
| 当前Graph识别 | fetch，确认e594d9d，阅读完整step/安装链/历史验收及合并决定 | 合并后回归PASS（该项被用户免除，NOT_RUN） |
| 静态审计 | 先行提交并推送29d492a；五项边界/适配器/伴随变化、R1独立条件明确 | 新候选设备路径已实测 |
| 旧Graph归档离线重算 | 原review_full_step_graph.py返回PERFORMANCE_CANDIDATE，保存ANCHOR_OFFLINE_REVIEW.json | 本轮候选通过或当前服务器仍有旧时延 |
| 新工具本地检查 | check_graph_ablation.py七项测试通过；语法/CLI检查通过；git diff --check通过 | HIP编译、Triton、native库、设备capture/replay通过 |
| 复核器拒绝路径 | 合成证据验证screen保持INCONCLUSIVE，Token篡改/manifest变化/测量中recapture/先计时后门槛均拒绝 | 合成样本是实测DCU结果 |
| 原Graph工具回归 | check_full_step_graph.py依赖无关检查通过（包括实际public_test动态loader与合成证据拒绝） | CPU tensor/DCU验收（本机没有所需运行环境） |

| 候选 | 捕获/生命周期/公共Token | 性能阶段 | 当前解释 |
|---|---|---|---|
| A3 no_native_mlp | NOT_RUN | NOT_RUN | INCONCLUSIVE，待服务器 |
| A5 no_custom_gelu | NOT_RUN | NOT_RUN | INCONCLUSIVE，待服务器 |
| A2 no_joint | NOT_RUN | NOT_RUN | INCONCLUSIVE，待服务器 |
| A1 no_expanded | NOT_RUN | NOT_RUN | INCONCLUSIVE，待服务器 |
| A4 no_grouped_qkv | NOT_RUN | NOT_RUN | INCONCLUSIVE，双布局统一内存成本已披露 |
| R1 revive_double_add（独立） | NOT_RUN，位模式/编译产物/真实边界门也未运行 | NOT_RUN | INCONCLUSIVE，不继承历史局部数值结论 |

可直接执行的完整服务器步骤在 ABLATION_DESIGN.md。输出使用显式的新会话目录；未提供任何自动选旧结果功能。每轮保留源码/环境/权重哈希、原始输出、生命周期、编译产物、失败堆栈、独立进程命令/时间/退出码、原Benchmark JSON与全部时延样本。

回传后：先校验完整manifest及来源身份，逐Token/生命周期/编译门独立重算，再重算逐负载性能与镜像进程方向。缺失、数值失败、捕获失败、不可比或不可复算均停止对应候选。失败文件也提交归档。复核报告与原始证据提交后等待人工评审；当前没有可提交的新硬件原始证据，不能预填通过结果。

源码中没有自动合并逻辑。main、integration、正式入口、baseline/public_test/Benchmark与权重文件均未修改。
