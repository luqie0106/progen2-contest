# Load2 Batch=8 执行效率专项 — 结论 NO_GAIN

分支 `exp/load2-batch-efficiency`，基线 `integration/fp32-optimized@73327df`（含 long-KV attention，
cap288 路径不变）。结论：B8 相对 B1 的额外设备成本全部可归因于固有工作，无可消除的 B8 特有低效。

## B1/B8 主要 Kernel 设备时间对照（cap288，256 token，6885 = 27 层 × 255 decode）

| Kernel | B1 per-call | B8 per-call | 判定 |
|---|---:|---:|---|
| `_attention`（fused，cap288）| 21.0us | 53.0us (+152%) | 公平：8× KV 读（28.3MB vs 3.5MB）在 2.5× 时间 |
| joined GEMM `triton_` | 31.6us | 32.7us | 持平（权重摊销）|
| fc_out（native，37.7MB）| 45.0us | 49.2us (+9%) | 公平（带宽受限）|
| out_proj（9.4MB，无 bias）| 17.7us | 27.4us (+55%) | 固有（latency-bound 小 GEMM）|

每 token 设备时间 B1=4845us / B8=6142us，B8/B1 = 1.268x。

## out_proj 候选被实测否定

假设：out_proj M=8 走 WGM1 解 +55%，类比 fc_out（M=8 用 WGM8 解 +9%）可路由到更快解。
枚举结果（`tools/enumerate_outproj_solutions.py`，151 解逐解设备计时）：

- M=8 最优 solution-index 9749 = **34.32us**（> 当前 ATen mm 27.4us）
- M=1 最优 8959 = 28.50us（> 当前 17.7us）

→ solution-index 路由比 ATen 默认更慢。根因：out_proj 是**无 bias 小 GEMM（latency-bound）**，
ATen `rocblas_sgemm` 启发式已优于 `rocblas_gemm_ex` 的 standard 解；fc_out 有效是因为它是**带宽受限
大 GEMM + 有 bias**。前提不成立，候选作废。

## 结论

**NO_GAIN**：B8 的 1.268x 额外成本 = 8× attention KV 读 + 8× 小 GEMM 计算的固有代价，无真实可消除的
Batch=8 特有低效。未改动运行时代码（仅新增测量/枚举/路由草稿工具，路由草稿 `ROUTES_PROJ` 保持 `-2`
ATen 透传、未启用）。

## 复现

```bash
git checkout 73327df   # 基线
python3 -u tools/compare_b1b8_device.py --submission submission --tokens 256
python3 -u tools/enumerate_outproj_solutions.py --submission submission
```
