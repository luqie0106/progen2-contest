# 审核报告：Load2 Batch=8 执行效率专项（P0）

提交人：性能工程师。审核人：lcr。

## 0. 结论

**NO_GAIN**。B8（Load2）相对 B1 的额外设备执行成本（1.268x）全部可归因于固有工作——8× attention KV 读 +
8× 小 GEMM 计算，未发现可消除的 Batch=8 特有低效。候选 out_proj 经枚举实测被否定。未改动运行时代码。

## 1. 提交信息

- 分支：`exp/load2-batch-efficiency`（已推送）
- 收口 commit：`bfc60de3971040fa879be3742a8cc1c2b4195c62`
- 基线：`integration/fp32-optimized@73327df`（含 long-KV attention；cap288 路径不变）
- 未改 integration/main；未干扰 Codex A。

## 2. 方法与证据

- 复用已有证据：`reports/fp32-current-evidence/`（旧集成 pre-graph，不适用当前基线）。
- 定向对照：`tools/compare_b1b8_device.py --tokens 256`，cap288 正确窗口，torch.profiler CUDA
  activities 逐 kernel 设备计时。
- 候选验证：`tools/enumerate_outproj_solutions.py`，out_proj [1536,1536] 151 个 rocBLAS 解逐解
  CUDA-event 计时。

## 3. 核心数据：B1/B8 主要 Kernel 设备时间对照

窗口 256 token，6885 = 27 层 × 255 decode；每 token 设备时间 B1=4845us / B8=6142us，**B8/B1 = 1.268x**。

| Kernel | B1 per-call | B8 per-call | 判定 |
|---|---:|---:|---|
| `_attention`（fused，cap288）| 21.0us | 53.0us (+152%) | 公平：8× KV 读（28.3MB vs 3.5MB）在 2.5× 时间 |
| joined GEMM `triton_` | 31.6us | 32.7us | 持平（权重摊销）✅ |
| fc_out（native，37.7MB，有 bias）| 45.0us | 49.2us (+9%) | 公平（带宽受限）✅ |
| out_proj（9.4MB，无 bias）| 17.7us | 27.4us (+55%) | 固有（latency-bound 小 GEMM）|

## 4. out_proj 候选被实测否定

假设：out_proj M=8 走 WGM1 解 +55%，类比 fc_out（M=8 用 WGM8 解 +9%）可路由到更快解。

枚举结果（151 解逐解设备计时）：

- M=8 最优 solution-index 9749 = **34.32us**（> 当前 ATen mm 27.4us）
- M=1 最优 8959 = 28.50us（> 当前 17.7us）
- M=4 最优 9464 = 30.50us

→ solution-index 路由比 ATen 默认更慢。**否定根因**：out_proj 是**无 bias 的小 GEMM（latency-bound）**，
ATen `rocblas_sgemm` 启发式已优于 `rocblas_gemm_ex` 的 standard 解；而 fc_out 有效是因为它是**带宽受限
大 GEMM + 有 bias**（bias 预写是必要成本，且 tile 选择影响大）。前提不成立，候选作废。

## 5. 逐项判定

- A. joined GEMM：Inductor max-autotune，M=8 与 M=1 同 tile 摊销，**无 B8 低效**。
- B. fc_out：native LinearPlan，M=8 正确路由 WGM8 解，+9% 为带宽受限的合理代价。
- C. fused attention（cap288）：grid=b*h 纯并行，+152% = 8× KV 读的公平代价（每 CTA 读自身 K/V，无重复）。
- D. graph replay / 数据移动：launch 数 B1=B8，无 B8 特有 copy / layout 转换 / 同步。

## 6. 交付物说明

- 完整 Token 与四负载结果：**N/A**（无候选 → 依规则不进行完整生成快筛）。
- 未改动运行时代码；仅新增测量/枚举工具与 `outproj_native` 路由草稿（`ROUTES_PROJ` 保持 `-2` ATen
  透传、**未启用**，作为后续参考）。
- 已重基到 lcr 更新的 integration `73327df`，`outproj_native/solution.py` 继承 `long_kv_attention`
  （避免组合时 Load3/Load4 回退）。

## 7. 复现命令

```bash
cd /public/home/xdzs2026_b0651/progen2-contest
git checkout exp/load2-batch-efficiency   # bfc60de
python3 -u tools/compare_b1b8_device.py --submission submission --tokens 256
python3 -u tools/enumerate_outproj_solutions.py --submission submission
```

## 8. 待 lcr 审核

1. 是否接受 Load2 B8 的 NO_GAIN 收口？
2. 后续若另找 B8 收益，方向建议：fused attention 的 N=512 padding（cap288 → next_pow2=512，44% 计算
   lane 浪费）——静态分析判定其被内存受限隐藏，若要实锤需一次 tile=288 的 kernel 对照（属「重写已有
   Attention kernel」，超出本任务允许范围，需单独授权）。
