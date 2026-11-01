#!/usr/bin/env python3
"""fc_out 非确定性来源消融诊断（只读，不碰集成分支、不改 bench 脚本）。

按 lcr「优先 A：确定性来源诊断」设计。固定权重/输入/输出布局/dtype(FP32)/device/stream，
逐项消融，定位 fc_out（K=6144 addmm）运行间数值波动来源：

  A0  baseline       当前默认配置，eager fc_out 重复执行
  A1  tf32_off       torch.backends.cuda.matmul.allow_tf32 = False
  A2  deterministic  torch.use_deterministic_algorithms(True)
  A3  k_dim          fc_in(K=1536) vs fc_out(K=6144) 真实权重孤立对照
  A5  kernel_name    torch.profiler 记录 fc_in / fc_out 实际 kernel 名

判据：某开关让 fc_out 的 max_ulp 归零（或 bitwise 变确定），即定位到该来源。
      若 A1/A2 均不归零，且 A5 显示 fc_out 走了 split-K / 不同 kernel，则来源是
      K=6144 触发的非确定归约（Cijk_S），需进一步做归约顺序/工作区诊断。

退出码：0 完成；2 用法错误。本脚本不写 result.json，只打印 JSON + 可选 --out 落盘。
"""
from __future__ import annotations

import argparse
import json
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


def ulp_max(got, expected):
    a = got.detach().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    b = expected.detach().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    oa = torch.where(a >= 0x80000000, (~a) & 0xFFFFFFFF, a | 0x80000000)
    ob = torch.where(b >= 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)
    return float((oa - ob).abs().max().item())


def repeat(call, runs):
    first = call().detach().clone()
    det = True
    mx = 0.0
    for _ in range(runs - 1):
        got = call().detach().clone()
        det = det and bool(torch.equal(got, first))
        mx = max(mx, ulp_max(got, first))
    return {"bitwise_deterministic": det, "max_ulp": mx}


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
        "purpose": "fc_out_nondeterminism_ablation",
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

    with torch.inference_mode():
        for B in [int(x) for x in args.batches.split(",")]:
            torch.manual_seed(20261101)
            src = torch.randn(B, 1, config.n_embd, device=device)
            fc_in_out = fc_in(src).detach().clone()
            gelu_out = gelu(fc_in_out).detach().clone()

            row = {}

            # A0 baseline
            row["A0_baseline_fc_out"] = repeat(lambda: fc_out(gelu_out), args.runs)

            # A1 tf32 off
            old_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                row["A1_tf32_off_fc_out"] = repeat(lambda: fc_out(gelu_out), args.runs)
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

            # A3 k_dim control: fc_in (K=1536) was already proven deterministic
            row["A3_fc_in_K1536"] = repeat(lambda: fc_in(src), args.runs)

            # A5 kernel names
            try:
                row["A5_kernels"] = {
                    "fc_in": kernel_names(lambda: fc_in(src), device),
                    "fc_out": kernel_names(lambda: fc_out(gelu_out), device),
                }
            except Exception as e:  # noqa: BLE001
                row["A5_kernels"] = {"error": repr(e)}

            report["ablation"][f"B{B}"] = row

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
