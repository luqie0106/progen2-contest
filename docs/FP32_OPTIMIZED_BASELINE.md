# FP32 持续优化基点

集成分支：`integration/fp32-optimized`。

状态：**FP32 Combined Candidate — Token Validated / Performance Validated**。
该标记仅指已保存的公开四负载生成一致性及各阶段的增量性能证据，
不代表所有输入验证、官方比赛评分或最终方案已经确定。

## 已验证运行时

- 最新验收提交：`4c379c6b91f77a712f48b3098dd7883dbdcd6702`。
- 最新实验来源：`exp/qkv-fp32-optimized`；真实 merge 回本分支，保留原功能和组合历史。
- 当前作品入口：`qkv_fp32_optimized/solution.py`。
- 固定 FP32、Math SDPA、grouped QKV 投影布局和 view-only head 拆分；SDPA layout 保持 native，不额外 contiguous。包含 Expanded RoPE Cache、FP32 RoPE Fusion、custom GELU，以及完整 head 的 RoPE 输出。
- 原集成入口 `attention_rope_layout/solution.py` 保留，作为不含 grouped QKV 的对照 A；更早的 `rope_fp32_fused_mlp/solution.py` 也保留。
- 不启用 compile-gelu、compile-mlp 或 KV 优化；保留原生动态 KV 行为。
- 原始参考入口仍为 `baseline/solution.py`，不修改它来指向优化方案。

当前 QKV 入口及其运行时依赖与最新验收提交相同。合并仅更新分支历史和集成说明，
没有改变已测计算路径。最新真实 DCU 四负载 ABBA（warmup=3、repeat=5、无 Profiler）
80 次测量全部 Token 一致，92,160/92,160；相对 `attention_rope_layout` 累计耗时下降
8.4504%，四负载两个 AB 对全部正向，且各负载 max(B)<min(A)。
B8/8 Token 冒烟通过，logits 不位相同。这是一轮公开负载增量验证，不能视为跨机器、
跨日稳定性或官方比赛成绩。完整原包、配置身份、日志、逐次 JSON 与离线复核见
[QKV 组合审核报告](analysis/qkv-fp32-optimized/REPORT.md)。

此前完整 head RoPE 的验收提交为 `de13eeff9e78dc73823df8ec9e37165deb79b961`，
相对 `rope_fp32_fused_mlp` 的同期增量耗时下降 4.7733%；见
[Attention RoPE 接入报告](analysis/attention-rope-layout-qmV3Vn/REPORT.md)。
此前 MLP 接入证据见 [历史审查](analysis/rope-fp32-fused-mlp-NWt1UW/REPORT.md)。

## 后续实验

从此基点创建独立功能分支，分别验证精度和相对当前基点的增量性能；
通过验证的功能再通过真实 Git merge 接回集成分支，不用复制文件或 cherry-pick 替代合并。
保留无收益或失败实验的原始记录，不将其默认启用。

加入本次 Attention RoPE 优化之前，相对原始 FP32 Baseline 的统一四负载 ABBA 已在提交 `0aeb598` 完成，
80 次测量生成一致率全部 100%，总体耗时下降 26.9089%，加速比 1.36816×；
四负载的两次配对均正向。该数字直接由同轮计时得到，没有相加历史增量。
Baseline 存在进程间漂移，不能视为任意环境的固定收益或比赛评分，
完整数据与边界见 [总收益对照报告](analysis/baseline-vs-fp32-XEZzyH/REPORT.md)。

上述 26.9089%、历史 4.7733% 和本轮 8.4504% 属于不同对照实验，不能相加或当作当前入口
相对原始 Baseline 的直接测量。当前 main 保持不变；后续实验以
`qkv_fp32_optimized` 为新对照入口，单独验证精度和增量性能。
