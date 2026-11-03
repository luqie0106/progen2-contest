> Final update: four-load BW formal ABBA PASS; POSITIVE_CANDIDATE. See FINAL.md. Historical blocked/NO_GAIN statements below are superseded by subsequent server evidence.

> Historical inherited summary. See REVIEW.md for corrected methodology and current ENVIRONMENT_BLOCKED delivery; old NO_GAIN inference is not accepted.

# 交接收尾 — joined projection Inductor max-autotune GEMM 实验

分支 `feat/joined-gemm-inductor` @ `9ea8611`（已推送）。控制点 `integration/fp32-optimized@3321e46`。
本实验仅 Phase-1（GEMM 快筛）已实跑；Phase-2 只有草稿，未启用。

## 结论（当前）

**`NO_GAIN`（倾向）**，差最后一项 `graph_capture_error` 确认。
核心事实已足够支撑：Inductor 生成 Triton kernel 且 kernel 更快，但 `torch.compile`
host 开销 ~350µs/次把它拖成 3.6× 慢，且外层 Graph 捕获失败——既无法在 eager 用，
也无法借 Full-step Graph 的 replay 消除 host 开销。

## 已确认的真实路径（供后续参考）

- 入口 `cross_module_gemm/solution.py`；joined 投影在 `cross_module_gemm/core.py:project`。
- GEMM = `F.linear(x[·,1,1536], W[10752,1536])`，`W = cat(qkv_proj[4608,1536], mlp.fc_in[6144,1536])`，
  无 bias 进 GEMM（fc_in bias 在切片后单独 add）。
- 当前 rocBLAS 主家族 `MT64x16x16 GSU1`（B4 为 WGM8），带宽受限（每层读 66MB 权重）。

## Phase-1 实测（真实 BW，20261103T102141）

| M | rocBLAS | Inductor 编译函数 | 降时 | Graph 捕获 |
|---|--:|--:|--:|:--:|
| 1 | 0.116 ms | 0.416 ms | −258% | FAILED |
| 4 | 0.112 ms | 0.413 ms | −269% | FAILED |
| 8 | 0.114 ms | 0.406 ms | −256% | FAILED |

- Inductor 生成 Triton GEMM kernel（`triton_mm_*`，未回退 ATen），autotune 最优 ~62µs；
  FP32 保持（TF32 关闭）。
- `measure()` 用 CUDA event，把「GPU 等 host 启动 kernel」的空转计入：416µs ≈ 350µs(host)
  + 62µs(kernel)。baseline 的 host 开销仅 ~35µs。
- 三个 M 的 `torch.cuda.CUDAGraph` 捕获全部 FAILED。

## 交付物

- `tools/bench_joined_gemm_inductor.py` — Phase-1 快筛脚本（已修 4 个 bug，跑通）。
- `joined_gemm_inductor/solution.py` — Phase-2 集成草稿（DRAFT，仅替换 joined GEMM 的
  `F.linear`，权重按参数传入，禁 cudagraphs，__init__ 预热）。
- `docs/analysis/joined-gemm-inductor/README.md` — 完整设计、真实路径、Phase-1 结果、
  队友证据。

## 待 xyx 处理

1. **取 `graph_capture_error`**（三档为何捕获失败），诊断命令：
   ```bash
   python -c "import json; d=json.load(open('/public/home/xdzs2026_b0651/results/joined-gemm-inductor-20261103T102141/result.json')); [print('M'+k,'|',d['M'+k].get('graph_capture_error'),'| fallback=',d['M'+k].get('fell_back_to_aten'),'| abs_err=',d['M'+k]['numerical']['max_abs_error']) for k in ('1','4','8')]; print('inductor_kernels(M1)=',d['M1'].get('inductor_kernels'))"
   ```
2. 若 error 是「nested cudagraph / 捕获不允许」→ 说明 `cfg.triton.cudagraphs=False`
   在此 DAS build 未生效，换正确关闭方式（如 `torch.compile(..., options={'triton.cudagraphs': False})`
   或 `cudagraph_trees`）再试；若 error 是 Inductor 固有限制（host 分配/同步破坏捕获）→
   直接 `NO_GAIN` 收口。
3. 即便捕获能修好：Triton 62µs vs rocBLAS 78.6µs/层 ≈ 省 17µs×27 ≈ 459µs/step（~7% 端到端），
   仍需 Phase-2 补 worker/run/check + 完整 Token + 四负载快筛；队友 `compiled-decode-tail`
   的先例是微基准 10–19% 但全模型 ABBA NO_GAIN，勿过度投入。

## 环境事实

- 服务器 worker-0，仓库 `/root/progen2-contest`；本机无 SSH 到 DCU，实测靠用户在服务器跑。
- 权重 `pytorch_model.bin`（3.06GB）被 gitignore，**必须逐文件软链**（`progen2/` 目录已在
  git 里，整目录软链不会生效）。
- Torch 2.4.1+das.opt2.dtk2504 / HIP 6.1.25065 / Triton 3.0.0+das.opt4 / FP32 highest / TF32 off。
- 三人共享 DCU，性能测量需串行（跑前确认空闲）。
