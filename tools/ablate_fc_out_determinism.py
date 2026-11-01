#!/usr/bin/env python3
"""fc_out 非确定性来源消融诊断（完整版，只读，不碰集成分支、不改 bench 脚本）。

按 lcr「优先 A：确定性来源诊断」设计。固定权重/输入/输出布局/dtype(FP32)/device/stream，
逐项消融，定位 fc_out（K=6144 addmm）运行间数值波动来源：

  A0  baseline       当前默认配置，eager fc_out 重复执行
  A1  tf32_off       allow_tf32=False（并对比开关前后 kernel 名，确认开关真生效）
  A2  deterministic  torch.use_deterministic_algorithms(True)
  A3  k_dim          真实权重 fc_in(K=1536) vs fc_out(K=6144) 孤立对照
  A5  kernel_name    torch.profiler 记录 fc_in / fc_out 实际 kernel 名
  A6  rocblas_log    ROCBLAS_LAYER=4 子进程，捕获 rocBLAS 对 K=1536/6144 GEMM 的
                     实际 kernel 名 + 是否 split-K（最硬证据，不依赖 torch 层开关）
  A7  k_sweep        固定 M=1536、扫 K∈{1536,2048,3072,4096,6144}，看 max_ulp 跳变
                     （split-K 触发阈值）

判据优先级：
  - A6 出现 split-K / 不同 kernel（K=6144 触发） → 来源是 K 触发的非确定归约；
  - A7 的 max_ulp 在某个 K 突然跳变 → 佐证 split-K 触发阈值；
  - A1 让 max_ulp 归零 → 来源 TF32（仅在 ROCm 上 allow_tf32 确实开启时有效）；
  - A2 让 max_ulp 归零 → 来源可被 torch 确定性算法约束的算法非确定；
  - fraction_gt_1（>1 ULP 元素占比）辅助判断整体波动，避免单看 max 被极值主导。

退出码：0 完成；2 用法错误。默认打印 JSON，--out 落盘。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import torch


def load_mlp(model_dir, device, layer_index=0):
    from mlp_fusion.gelu import FusedNewGELU
    from models.progen.modeling_progen import ProGenForCausalLM

    model = ProGenForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    mlp = model.transformer.h[layer_index].mlp
    mlp.act = FusedNewGELU(mlp.act).eval()
    mlp.eval()
    mlp.to(device)
    return mlp, model.config


def ulp_distance(got, expected):
    a = got.detach().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    b = expected.detach().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    oa = torch.where(a >= 0x80000000, (~a) & 0xFFFFFFFF, a | 0x80000000)
    ob = torch.where(b >= 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)
    return (oa - ob).abs().to(torch.float64)


def repeat(call, runs):
    first = call().detach().clone()
    det = True
    mx = 0.0
    frac = 0.0
    for _ in range(runs - 1):
        got = call().detach().clone()
        det = det and bool(torch.equal(got, first))
        d = ulp_distance(got, first)
        mx = max(mx, float(d.max().item()))
        frac = max(frac, float((d > 1).float().mean().item()))
    return {"bitwise_deterministic": det, "max_ulp": mx, "fraction_gt_1": frac}


def kernel_names(call, device, n=10):
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        call()
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call()
        torch.cuda.synchronize(device)
    return sorted({e.key for e in prof.key_averages()})


def rocblas_log(K_list, device, n=5):
    """在子进程里设 ROCBLAS_LAYER=4，跑合成 GEMM，捕获 rocBLAS 层 kernel 日志。"""
    code = (
        "import os\n"
        "os.environ['ROCBLAS_LAYER']='4'\n"
        "import torch\n"
        "torch.manual_seed(0)\n"
        "dev='cuda:0'\n"
        "M=1536\n"
        f"for K in {list(K_list)}:\n"
        "    w=torch.randn(M,K,device=dev)\n"
        "    x=torch.randn(1,K,device=dev)\n"
        f"    for _ in range({n}):\n"
        "        torch.nn.functional.linear(x,w)\n"
        "    torch.cuda.synchronize(dev)\n"
        "print('DONE')\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, text=True, timeout=120)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}

    keys = ("gemm", "cijk", "split", "workspace", "rocblas", "alpha", "beta", " trans", "k=")
    filtered = []
    for line in (r.stderr.splitlines() + r.stdout.splitlines()):
        low = line.lower()
        if any(k in low for k in keys):
            filtered.append(line)
    return {
        "done": "DONE" in r.stdout,
        "filtered": filtered[-80:],
        "stderr_tail": r.stderr[-3000:],
    }


def k_sweep(M, K_list, device, runs=32):
    rows = {}
    with torch.inference_mode():
        for K in K_list:
            torch.manual_seed(0)
            w = torch.randn(M, K, device=device)
            x = torch.randn(1, K, device=device)
            first = torch.nn.functional.linear(x, w).detach().clone()
            det = True
            mx = 0.0
            frac = 0.0
            for _ in range(runs - 1):
                got = torch.nn.functional.linear(x, w).detach().clone()
                det = det and bool(torch.equal(got, first))
                d = ulp_distance(got, first)
                mx = max(mx, float(d.max().item()))
                frac = max(frac, float((d > 1).float().mean().item()))
            rows[f"K{K}"] = {"bitwise_deterministic": det,
                             "max_ulp": mx, "fraction_gt_1": frac}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--runs", type=int, default=32)
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = args.device
    mlp, config = load_mlp(args.model_dir, device, args.layer)
    fc_in, fc_out, gelu = mlp.fc_in, mlp.fc_out, mlp.act

    report = {
        "purpose": "fc_out_nondeterminism_ablation_v2",
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "allow_tf32_default": getattr(torch.backends.cuda.matmul, "allow_tf32", None),
        "n_embd": config.n_embd,
        "fc_in_K": fc_in.in_features,
        "fc_out_K": fc_out.in_features,
        "runs": args.runs,
        "ablation": {},
    }

    K_SWEEP = (1536, 2048, 3072, 4096, 6144)

    with torch.inference_mode():
        for B in [int(x) for x in args.batches.split(",")]:
            torch.manual_seed(20261101)
            src = torch.randn(B, 1, config.n_embd, device=device)
            fc_in_out = fc_in(src).detach().clone()
            gelu_out = gelu(fc_in_out).detach().clone()

            row = {}

            # A0 baseline
            row["A0_baseline_fc_out"] = repeat(lambda: fc_out(gelu_out), args.runs)

            # A1 tf32 off + kernel 对比（确认开关真生效）
            old_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                row["A1_tf32_off_fc_out"] = repeat(lambda: fc_out(gelu_out), args.runs)
                row["A1_kernels_tf32_off"] = kernel_names(lambda: fc_out(gelu_out), device)
            except Exception as e:  # noqa: BLE001
                row["A1_tf32_off_fc_out"] = {"error": repr(e)}
            finally:
                if old_tf32 is not None:
                    torch.backends.cuda.matmul.allow_tf32 = old_tf32

            # A2 deterministic
            try:
                torch.use_deterministic_algorithms(True)
                row["A2_deterministic_fc_out"] = repeat(lambda: fc_out(gelu_out), args.runs)
            except Exception as e:  # noqa: BLE001
                row["A2_deterministic_fc_out"] = {"error": repr(e)}
            finally:
                torch.use_deterministic_algorithms(False)

            # A3 k_dim control: fc_in (K=1536)
            row["A3_fc_in_K1536"] = repeat(lambda: fc_in(src), args.runs)

            # A5 kernel names (default config)
            row["A5_kernels"] = {
                "fc_in": kernel_names(lambda: fc_in(src), device),
                "fc_out": kernel_names(lambda: fc_out(gelu_out), device),
            }

            report["ablation"][f"B{B}"] = row

    # A6 / A7 与 batch 无关，跑一次即可
    report["A6_rocblas_log"] = rocblas_log(K_SWEEP, device)
    report["A7_k_sweep_M1536"] = k_sweep(1536, K_SWEEP, device, args.runs)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
