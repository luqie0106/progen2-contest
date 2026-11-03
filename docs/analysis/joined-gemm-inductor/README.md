> Final update: four-load BW formal ABBA PASS; POSITIVE_CANDIDATE. See FINAL.md. Historical blocked/NO_GAIN statements below are superseded by subsequent server evidence.

> Historical inherited summary. See REVIEW.md for corrected methodology and current ENVIRONMENT_BLOCKED delivery; old NO_GAIN inference is not accepted.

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

### 当前路径（队友 GEMM 归因 `feat/graph-gemm-attribution@73a9d94`，高可信）

- joined 的冻结 replay 主家族：B1 = `MT64x16x16 GSU1`（2.123 ms/step）、
  B4 = `MT64x16x16 GSU1 WGM8`（2.135 ms/step），81 次直接形状/launch 关联 + 逐层锚点。
- 权重每层 66.06 MB（10752×1536×4B），batch 内共享；理想 AI 仅 0.5（B1）/2（B4）
  FLOP/byte → **joined 是带宽受限**，不是算力受限。Inductor 要在 Triton 里胜过这条
  rocBLAS Tensile 路径，必须在读 66MB 权重上更省带宽/更好复用，而非拼算力。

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
# 权重文件是 gitignore 不跟踪的；progen2/ 目录已在 git 里，必须逐文件软链权重。
for source in /root/progen2-contest/progen2/checkpoints/progen2-medium/*; do
    target="progen2/checkpoints/progen2-medium/$(basename "$source")"
    if [ ! -e "$target" ]; then ln -s "$source" "$target"; fi
done
python tools/bench_joined_gemm_inductor.py --out /public/home/xdzs2026_b0651/results/joined-gemm-inductor-$(date +%Y%m%dT%H%M%S)
```

输出 `result.json`（含每 M 的 baseline/inductor 延迟、kernel 名、数值、Graph 捕获）。

## Phase-1 实测结果（真实 BW，20261103T102141）

| M | rocBLAS baseline (median) | Inductor 编译函数 (median) | 降时 | Graph 捕获 |
|---|---:|---:|---:|:--:|
| 1 | 0.116 ms | 0.416 ms | −258% | FAILED |
| 4 | 0.112 ms | 0.413 ms | −269% | FAILED |
| 8 | 0.114 ms | 0.406 ms | −256% | FAILED |

关键发现：

- **Inductor 未回退**：autotune 生成了 Triton GEMM kernel（M=1 最优 `triton_mm_10`
  0.0616 ms，M=4 最优 0.0621 ms）。FP32 保持（TF32 warning 显示未启用）。
- **Triton kernel 本身更快**：62µs vs rocBLAS eager 114µs（约 −45%）。
- **但 torch.compile host 开销 ~350µs/次**（Dynamo guard + Inductor dispatch）主导了
  实测：416µs ≈ 350µs(host) + 62µs(kernel)。CUDA event 计时把 GPU 等 host 的空转也算进去。
- **Graph 捕获三档全 FAILED**：外层 `torch.cuda.CUDAGraph` 无法捕获编译函数，故无法
  借 Full-step Graph 的 replay 消除 host 开销。
- 结论待 `graph_capture_error` 定位：若是 Inductor 固有限制 → `NO_GAIN`；若是
  cudagraphs 开关名不对（DAS build）→ 换正确关闭方式再试一次。

## 相关既有证据（队友 `feat/compiled-decode-tail`，已终审 NO_GAIN）

- 队友已在此 DAS build（Torch 2.4.1 / HIP 6.1.25065 / Triton 3.0.0）上用
  `torch.compile(backend='inductor', fullgraph=True)` 编译「残差 + 下一层 LN」边界，
  **确认 Inductor 可生成 Triton kernel、可被 CUDA Graph 捕获回放、数值 FP32 级**
  （LN max abs diff ~1e-7）。这说明本 build 上 Inductor 基本可用。
- 但那是 elementwise+LN 融合，**不是 GEMM**，且未用 `max-autotune`；其全模型四负载
  ABBA 最终 `NO_GAIN`（B4/32/512 未过全样本分离）。教训：即便微基准降时 10–19%，
  也可能过不了全模型 ≥1%/全样本分离门槛。
- 本实验专门测 **joined projection GEMM 的 max-autotune**，与该边界不同，仍需实跑。

## 判定

- 若 inductor 稳定降时且数值/Token/Graph 均 OK → 进入 Phase 2（仅替换 joined
  projection GEMM，完整 Token + 两对进程快筛）。
- 若回退 ATen/rocBLAS、或无收益、或数值漂移 → 记录原因，`NO_GAIN`/`NUMERICAL_FAILURE`
  收口，不反复调参。
- 注：Phase-1 权重按参数传入（与 Phase-2 按层传权重一致，也匹配本 build 上队友
  `feat/compiled-decode-tail` 已跑通的 fullgraph 模式），因此 Inductor 无法把权重当
  编译期常量做预打包。若这样输给 rocBLAS，即为「无预打包」结论；预打包变体（27 个
  编译期常量）是可能的后续，但不在 Phase-1 范围内。
