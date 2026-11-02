# 完整Token验收：20261101-175301 前置检查阻塞

**INCONCLUSIVE；不允许进入Gate2。** A/C worker均未启动，没有Token输出、路由或DCU数值结果；same/total为0/0表示未采集。Gate2、Benchmark、Profiler均NOT_RUN。

原始包 `data/20261101-175301.raw-results.tar.gz`，SHA256 `eee549531091dc0105c8d7765bc01bd320eafbceea62e38e0046375fd4ae54dc`，保留不变。failure.json明确记录阻塞项为 `?? out-proj-rocblas-headers-20261101T095117Z.tar.gz`。

此前每个根目录归档逐一允许的策略导致其他独立实验回传包不断触发同类阻塞。现仅对前置检查改为允许仓库根目录未跟踪的 `.tar.gz` 数据归档；运行器不加载这些归档，实际模型/输入仍使用明确固定路径并记录哈希。完整工作区条目仍保存并要求运行前后一致。tracked改动、未知脚本、子目录内未知文件或伪装的归档目录不放行。

这不是放宽Token标准、修改候选、忽略源码改动或自动重试。补充本地正反例测试；新提交后使用新session重新运行。完整Token验收仍需真实输出与全路由证据，不能因前置检查修复而宣称通过。
