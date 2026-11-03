# Joined Projection — Inductor max-autotune GEMM 实验（Phase 1）

分支 `feat/joined-gemm-inductor`，基点 `integration/fp32-optimized` @ `3321e46`。

## 目标

确认 PyTorch Inductor `max-autotune` 能否在真实 joined projection GEMM 上超过
当前 rocBLAS GSU1 路径，且保持 FP32 highest / TF32 off 的 Token 一致。

## 已确认的真实执行路径（以源码为准）

- 入口 `cross_module_gemm/solution.py`，投影在 `cross_module_gemm/core.py:project`。
- 调用：`F.linear(x, W)`，`x = ln_1(h)` 形状 `[B,1,1536]`，`W` 形状 `[10752,1536]`
  （`torch.cat((qkv_proj.weight [4608,1536], mlp.fc_in.weight [6144,1536]), dim=0)`）。
- 无 bias 进 GEMM：`F.linear(x, W)` 无 bias；fc_in bias `[6144]` 在切片后单独
  `joined[...,3W:] + bias` 做逐元素 add。
- 输出 `joined [B,1,10752]` 再切成 `qkv=joined[...,:4608]`、`mlp_input=joined[...,4608:]+bias`。
- 因此目标 GEMM：`M=B ∈ {1,4,8}`，`N=10752`，`K=1536`，`x` 与 `W` 均 FP32 连续。
- 无输入重排/输出切片前的额外拷贝（`torch.cat` 权重在构造期一次性完成，不在计时内）。

## 快筛脚本

`tools/bench_joined_gemm_inductor.py`：

- 加载真实模型取真实 `joined_weight`/`bias`（值真实），输入 `x` 用随机 FP32
  `[M,1,1536]`（形状/精度/布局真实；GEMM 耗时与值无关）。
- M ∈ {1,4,8}，每条路径：CUDA event 计时、A/B 交替 3 轮、充分预热、编译+autotune
  全部在计时前完成。
- 报告：Inductor 支持项与配置、实际选中的 CUDA kernel 名（profiler）、是否回退
  ATen/rocBLAS、精度状态（含 Inductor 自身 `allow_tf32`）、数值误差、输入输出
  stride、HIP Graph 捕获/回放是否成功。

## 服务器命令（最短）

```bash
cd /root/progen2-contest && git fetch origin
work=$(mktemp -d -p /public/home/xdzs2026_b0651/results jgi.XXXX)
git worktree add --detach "$work" origin/feat/joined-gemm-inductor
cd "$work"
if [ ! -e progen2 ]; then ln -s /root/progen2-contest/progen2 progen2; fi
python tools/bench_joined_gemm_inductor.py --out /public/home/xdzs2026_b0651/results/joined-gemm-inductor-$(date +%Y%m%dT%H%M%S)
```

输出 `result.json`（含每 M 的 baseline/inductor 延迟、kernel 名、数值、Graph 捕获）。

## 判定

- 若 inductor 稳定降时且数值/Token/Graph 均 OK → 进入 Phase 2（仅替换 joined
  projection GEMM，完整 Token + 两对进程快筛）。
- 若回退 ATen/rocBLAS、或无收益、或数值漂移 → 记录原因，`NO_GAIN`/`NUMERICAL_FAILURE`
  收口，不反复调参。
