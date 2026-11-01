# FP32 Residual / LayerNorm 融合可行性审查

**最新结论：NO-GO（real-input.VH7Vr1，当前nan-right调用路径）**。真实数值通过、Kernel 2→1且临时分配减少，但同步host约慢2.34倍，停止扩大实验和集成。详见real_input_VH7Vr1_review.md。下文初始审查及阶段记录按历史保留。

结论：**NEED MORE EVIDENCE**。存在真实的跨层 Add → LayerNorm，但不能据此批准 Triton LayerNorm 实现。优先的局部候选是保持两次 FP32 舍入的双 Add 融合，其验证成本和数值风险低于跨层归约融合。本轮仅离线审查，没有导入 Torch、运行 DCU 或修改运行时代码。

## 版本身份与分支保护

审查日期 2026-11-01（Asia/Shanghai）。用户提供的 macOS 路径在本机对应 `C:/Users/wl/progen2-contest`。

- 初始工作分支 `feat/kv-cache-opt`，HEAD `54521f0de3301f9aad91f60c92aa22bb06243f7a`。
- 初始有其他任务的未跟踪文件及既有 worktree；没有覆盖、清理或暂存它们。应用任务列表证实另一个 active chat 使用相同 cwd，因此禁止 checkout。
- 只读远端查询确认目标分支当时不存在；集成分支远端为 `8a0d526b5f7ce49a30736d05c841aee093e30c01`。fetch 后以此作为精确 Baseline，不采用旧缓存 `40c8d8c...`。
- 报告分支 `feat/fp32-residual-layernorm` 直接以 Baseline 为父提交，通过隔离 Git index 提交报告；当前工作分支保持不变。没有新建 worktree、merge、rebase 或 cherry-pick。
- Trace 实际运行提交为 `11e27f85bf3e64202c0e3772bf19571eae762a28`，不是审查 Baseline。已比较 progen2、baseline、qkv_fp32_optimized、attention_rope_layout、rope_cache、rope_fp32_fused、rope_fp32_fused_mlp、mlp_fusion 的两提交差异，为空。证明本任务关注的运行路径一致，不将两 SHA 混称同一次运行。

## 核心判断

1. 27 个并行 Pre-LN Block，每 Block 只有 ln_1，没有 ln_2；模型末尾有 ln_f。
2. `z=LN(x); a=Attention(z); m=MLP(z); y=(a+m)+x`。边界为 Block i 的最终 Add → Block i+1 的 ln_1，最后 Block → ln_f。
3. 原始 Trace 的 Runtime correlation 证实 LN 和 Add 有独立 GPU Kernel。双 Add 的临时值可从源码推断可消除；Trace 没有地址/别名证据，不能声称已测得分配字节或 HBM 流量。
4. B1 更可能受提交开销影响，但目前不能证明 B1 比 B8 加速更多；两者 Kernel 数相同，测得设备开销不按 batch 线性增长。
5. LN 最危险的是 mean/variance 的归约树、rsqrt 与 affine 的舍入；双 Add 最危险的是重结合。
6. 目前不批准 Triton Residual+LN 实现。下一阶段唯一最小实验见 next_experiment_decision.md；本轮未启动。
7. 独立双 Add 融合更适合作为首个数值试验。已有报告提出 GEMM 筛选，但属本任务范围外，不据此修改 GEMM。

阅读顺序：forward_graph.md → trace_evidence.md → fusion_candidates.md → numerical_risks.md → next_experiment_decision.md。

离线复算：在仓库根目录运行 `python reports/fp32-residual-layernorm/analyze_evidence.py`。脚本只读取固定提交中的原包与汇总，生成 evidence_analysis.json；无需设备、外网或 Torch。

## 切换与补充审查记录

共享工作区其他任务转为idle后，按用户授权备份并校验冲突文件，已切换到本审查分支。初始分支及保护记录仍保留。补充审查新增 boundary_samples.csv（432行），复算两次Add及下一LN的时序；详细限制见 trace_evidence.md。结论和唯一下一实验不变。

最新硬件诊断：diagnostic.9THfbp 的编译检查通过，但合成 NaN 输入仍有118个位差异，当前候选 NO-GO for timing。真实输入通过不等于全位模式验收通过；详见 diagnostic_9THfbp_review.md。

4096组传播矩阵已审查：1552组NaN位模式差异，原生右NaN优先与候选左NaN优先的分阶段经验模型均无例外（限已测域）。当前候选仍NO-GO for timing。详见nan_propagation_hQ4K4b_review.md。

修正版nan-right.ANvHcx矩阵与edge全部逐位通过，原依赖门误判已对真实产物离线复核通过。整体状态NEED MORE EVIDENCE，尚无性能或完整Token验收，详见nan_right_ANvHcx_review.md。

扩展原包extended.vI9djg的60组配置零位差异，源码/600文件及完整Tensor已独立复核；GO仅限进入真实输入复核和微计时准备，整体仍NEED MORE EVIDENCE。跨Torch版本seed重放限制已显式记录，详见extended_vI9djg_review.md。
