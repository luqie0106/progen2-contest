# MEASUREMENT — graph-prefill-kv-direct Phase 1B（DCU 快筛）

> 状态：完成（快筛 Pilot），触发止损规则 A → NO_GO。
> 冻结基线：`8eeab99`；分支 `feat/graph-prefill-kv-direct`。

## 1. 环境与身份
- 设备：BW DCU gfx936 / Torch 2.4.1 / HIP 6.1.25065 / FP32
- 工具：`tools/measure_prefill_kv_copy.py`（非侵入，不修改 full_step_graph 源码）
- 负载：`load4_b4_l512_g64`（B4/P512/G64，Prefill KV 搬运最大，lcr 指定的第一优先负载）

## 2. 结果（median，repeat=5）

| 指标 | 值 | 口径 | 备注 |
|---|---|---|---|
| total | **694.787 ms** | wall-clock 完整 generate | 官方计时口径 |
| copy | **2.38 ms** | GPU Event，54 次 prefill copy | 设备时间 |
| zero | **0.7573 ms** | GPU Event，全量清零 | **计时外** |
| **copy_share** | **0.3426%** | copy_gpu / total_wall | 设备成本占比 |

## 3. 对照 lcr Phase 1B 九项

已记录：
- [x] copy 次数：54（27 层 × k/v）
- [x] shape / dtype / device：源 `(B,H,L,D)` permute 非连续 → 目标 `(B,H,capacity,D)` 连续，FP32
- [x] copy 设备时间：2.38 ms（HIP Event）
- [x] 完整 generate 墙钟：694.787 ms
- [x] 原始数据：`results/kv-copy-load4.json`（+ `.log`）
- [x] 环境与源码身份：git commit + sha256 + torch/hip（`identity` 字段）

未记录（**止损规则 A 已触发，无需继续**）：
- [ ] CPU dispatch/launch 开销（lcr P1-3）
- [ ] copy kernel 计数（需 profiler）
- [ ] stride 明细
- [ ] buffer 地址（`solution.diagnostics()` 可提供 `kv_pointers`）

## 4. 口径说明（对齐 lcr 5 条修正）

- `copy_share` = 设备 copy 时间 / 官方墙钟，是**「纯消除 54 次 copy」的局部上界**，非整体 fusion 收益上界（P0-2）。
- CPU dispatch 开销未测；54 次 copy 的 launch 大多被 prefill 的 GPU 执行掩盖，即便全计入仍属微小（P1-3）。
- 本测量为 repeat=5 快筛，非 A/A、非 ABBA（P1-4）。
- `zero` 在计时外，仅记录、不参与收益判定（P1-5）。

## 5. 止损判定

`copy_share = 0.34% ≪ 2%` 阈值 → 触发 lcr 止损规则 A → **停止 direct-write → NO_GO**（见 `DECISION.md`）。
