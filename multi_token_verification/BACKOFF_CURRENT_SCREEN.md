# 历史候选冷却策略：最新 integration 对照

本分支真实合并现有 `exp/real-history-screen@17685bf5658f3589fd0bc55a0313b7c8925de646`
和 `origin/integration/fp32-optimized@48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`。
真实对照使用 `submission/solution.py -> fc_out_integration.solution.Solution`，
Load2/3 检查 27 层 fc_out 均绑定最新 split-K4 路由及 Graph 未在计时区间捕获。
历史候选的计算路径保持原实验，未宣称也使用 split-K4。

已复核的 `b6b1f9a` Load3 B2 填充快筛（证据包 SHA-256
`4c194a548eb03740ec946a1b858459bc5a9260ba81a6171269e86961d8c5e9af`）
中，原 B2 2.675186 s，填充 B4 2.720687 s，单样本无正向信号；本次关闭填充，
不重跑该方案。两个合法候选分别使用固定四轮冷却及递增冷却；每个请求的历史表、
状态和生成均独立，参考仅在返回后检查。

运行 `bash tools/run_multi_token_verification.sh --stage real-backoff`。依次测同轮最新
integration 对照、固定冷却、递增冷却，包含 Load2/3 完整生成。初始化、编译、
Graph 准备与 reset 在计时外，完整计时包含 prefill、候选、验证、同步及输出转换。
所有输出须与同轮对照和参考完全一致，检查 FP32、逻辑 KV、逐行推进和分派。
失败停止，保存原始证据；脚本退出时打包并打印 EVIDENCE_TAR。

性能阶段预先限定为固定顺序各一次的探索性快筛，不能称为正式成绩：递增冷却须在
两个负载均较固定冷却及各自最新 integration 对照至少降时 2%，才考虑独立镜像
复测；任一负载未达门槛则停止该候选晋级，不自动复测。无论快筛结果如何均保留
全部原始样本；单次样本正向仅为后续复测依据，不证明稳定收益。

真实 gfx936 性能和 Token 尚未运行，本地控制逻辑不替代硬件结果。旧 B2 原始证据
仍按其执行版本和旧集成身份复核，不重标为本分支测量。
