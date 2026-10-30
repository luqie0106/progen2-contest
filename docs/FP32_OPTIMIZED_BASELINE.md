# FP32 持续优化基点

集成分支：`integration/fp32-optimized`。

状态：**FP32 Combined Candidate — Token Validated / Performance Validated**。
该标记仅指已保存的公开四负载生成一致性及相对 RoPE fused 的增量性能证据，
不代表所有输入验证、官方比赛评分或最终方案已经确定。

## 已验证运行时

- 运行时提交：`48777bcc869c3f3eaa32d29a5b560f40b61069da`。
- 实验来源：`exp/rope-fp32-fused-mlp`；作为已完成实验保留。
- 作品入口：`rope_fp32_fused_mlp/solution.py`。
- 固定 FP32、Math SDPA、native QKV，包含 Expanded RoPE Cache、FP32 RoPE Fusion、custom GELU。
- 不启用 compile-gelu、compile-mlp 或 KV 优化；保留原生动态 KV 行为。
- 原始参考入口仍为 `baseline/solution.py`，不修改它来指向优化方案。

本集成基点只增加实验文档，运行时代码与上述验证提交完全一致。
完整证据和边界见 [本轮审查](analysis/rope-fp32-fused-mlp-NWt1UW/REPORT.md)。

## 后续实验

从此基点创建独立功能分支，分别验证精度和相对当前基点的增量性能；
通过验证的功能再通过真实 Git merge 接回集成分支，不用复制文件或 cherry-pick 替代合并。
保留无收益或失败实验的原始记录，不将其默认启用。

相对原始 FP32 Baseline 的总收益尚未在本轮统一配对计时，不能将历史增量相加。
后续可直接在集成分支分别加载 `baseline` 与 `rope_fp32_fused_mlp` 做同环境测试，
无需切换 main。当前 main 保持不变，继续优化，不进入比赛收尾流程。
