# MEASUREMENT — graph-prefill-kv-direct Phase 1B（DCU 快筛 + 补充闭合）

> 状态：完成。快筛 Pilot 触发止损规则 A → NO_GO；补充闭合脚本补齐 lcr 九项剩余项 + P1-3 + P1-5。
> 冻结基线：`8eeab99`；分支 `feat/graph-prefill-kv-direct` @ `fd6b35b`。

## 1. 环境与身份

- 设备：BW DCU gfx936 / Torch 2.4.1 / HIP 6.1.25065 / FP32
- 负载：`load4_b4_l512_g64`（B4/P512/G64，Prefill KV 搬运最大，lcr 指定的第一优先负载）
- 工具：`tools/measure_prefill_kv_copy.py`（主测）、`tools/measure_prefill_kv_supp.py`（补充闭合）；均非侵入，不改 full_step_graph 源码

## 2. 主测结果（median，repeat=5）

| 指标 | 值 | 口径 | 备注 |
|---|---|---|---|
| total | **694.787 ms** | wall-clock 完整 generate | 官方计时口径 |
| copy | **2.38 ms** | GPU Event，54 次 prefill copy | 设备时间 |
| zero | **0.7573 ms** | GPU Event，全量清零 | **计时外** |
| **copy_share** | **0.3426%** | copy_gpu / total_wall | 设备成本占比 |

## 3. 补充闭合结果（`measure_prefill_kv_supp.py`，load4，warmup=3）

| 项 | 值 | 说明 |
|---|---|---|
| CPU dispatch（54 次 copy 纯调度） | **0.9469 ms** | perf_counter 无 sync；≈17.5µs/copy，远小于 prefill GPU 时长，被掩盖（P1-3）|
| copy 设备时间（HIP Event） | **2.4194 ms** | 与主测 2.38ms 一致（~1.7% 抖动）|
| copy 设备时间（profiler 合计） | **2.4155 ms** | 54 次 `elementwise_kernel`（direct_copy）device 时间 |
| copy kernel 数 | **54** | 27 层 × k/v = 54 个 `elementwise_kernel`；profiler 另计 54 个 `hipLaunchKernel`（launch 事件）+ 1 个 sync，故 `profiler_total_kernel_count=109` 是「launch + kernel + sync」之和，**真实 copy kernel = 54** |
| 无 reset 连续请求（P1-5） | same/cross 全 True | 同输入连跑两次 + 跨输入连跑，均与参考一致 |

## 4. 对照 lcr Phase 1B 九项（全部闭合）

- [x] ① copy 次数：54（27 层 × k/v）
- [x] ② shape/stride/dtype/device：源 `(4,16,512,96)` permute 非连续（`k_contiguous=false`、`k_stride=[786432,96,1536,1]`）→ 目标 `(4,16,576,96)` 连续（`k_contiguous=true`、`k_stride=[884736,55296,96,1]`），FP32
- [x] ③ copy 设备时间：2.38–2.42 ms（三路一致）
- [x] ④ CPU dispatch：0.9469 ms（被 GPU 掩盖）
- [x] ⑤ 完整 generate 墙钟：694.787 ms
- [x] ⑥ copy kernel 数：54
- [x] ⑦ buffer 地址：`key_ptr` 27 + `value_ptr` 27（每层独立静态 buffer）
- [x] ⑧ 原始数据：`data/graph-prefill-kv-direct/kv-copy-supp.json`（sha256 `29730a9558abd1fbb4c22ebe5aa777f18c552679aa94982abc6d36992b1240d6`）
- [x] ⑨ 环境与源码身份：HEAD `fd6b35b`、脚本 blob `c2107078`、torch/hip 字段

## 5. 口径说明（对齐 lcr 5 条修正）

- `copy_share` = 设备 copy 时间 / 官方墙钟，是**「纯消除 54 次 copy」的局部上界**，非整体 fusion 收益上界（P0-2）。
- CPU dispatch 0.95ms 虽在 prefill→decode 关键路径上，但极小且被 GPU 执行掩盖（P1-3）。
- 本测量为 repeat=5 快筛，非 A/A、非 ABBA（P1-4）。
- `zero` 在计时外，仅记录、不参与收益判定；无 reset 连续请求独立已实测（P1-5）。

## 6. 测量命令（复现）

```bash
# 主测（copy/zero/total 三指标 + copy_share）
python3 -u tools/measure_prefill_kv_copy.py --submission full_step_graph --load load4_b4_l512_g64 --warmup 3 --repeat 5 --out results/kv-copy-load4.json

# 补充闭合（CPU dispatch + kernel 数 + stride/buffer + 无 reset 独立性）
python3 -u tools/measure_prefill_kv_supp.py --submission full_step_graph --load load4_b4_l512_g64 --warmup 3 --out data/graph-prefill-kv-direct/kv-copy-supp.json
```

## 7. 止损判定

`copy_share = 0.34% ≪ 2%` 阈值 → 触发 lcr 止损规则 A → **停止 direct-write → NO_GO**（见 `DECISION.md`）。

## 8. 下一步（闭合后）

- P1-3 / P1-5 / 九项已全部闭合，无遗留 DCU 待办。
- 收口：把本测量结论回 lcr（NO_GO + 证据链完整），任务结束，不进入 Phase 2、不改模型前向。
