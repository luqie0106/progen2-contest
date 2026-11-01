#!/usr/bin/env python3
"""Minimal HIP graph capture/replay capability probe for the gfx936 DCU.

Does NOT load the 2.9G model weights. Before any Phase 2 implementation, answer
three hard capability questions and record two capture-semantics diagnostics:

  primitive scope (default)
    1. Does torch.cuda.CUDAGraph capture/replay work on this HIP device?
    2. Can a rocBLAS GEMM (torch.matmul) be captured and replayed?
    3. Can a Triton HIP elementwise kernel be captured with a pre-allocated
       output buffer (the pattern the real fused RoPE/GELU kernels use)?
    4. diagnostic: does an in-capture allocation (torch.empty_like) succeed via
       the graph private memory pool, or fail?
    5. negative control: does a host sync (.item()) inside capture raise, proving
       capture is actually active?

  mlp scope (stage 2, run only after primitive passes)
    6. Can the real ProGenMLP chain (fc_in -> FusedNewGELU -> fc_out) be captured
       and replayed? Builds a single medium-width MLP with random weights; no
       full model load. The real FusedNewGELU allocates its output with
       torch.empty_like on every call, so this also reports whether that
       allocation is handled by the graph pool or must be refactored.

Every positive probe compares "graph replay" against "a direct eager call of the
same function with the same inputs" (bitwise), plus a determinism check (same
input replayed twice) and an input-response check (different inputs give
different outputs). Together these prove the replay really re-executes with the
current buffer contents rather than returning a stale output.

Timings are diagnostic only: they separate capture cost from steady replay cost
and never measure a model end-to-end, so they are NOT a performance claim.
Formal proof that a replay is a real `hipGraphLaunch` (vs silent eager fallback)
belongs to Phase 4 via `tools/profile_inference.py` / `tools/analyze_launch_overhead.py`,
which already whitelist `hipGraphLaunch` / `cudaGraphLaunch`.

Exit code 0 means every probe in the selected scope reported its expected status.
Any unexpected result exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "progen2") not in sys.path:
    sys.path.insert(0, str(ROOT / "progen2"))

# Triton kernels must see ``triton``/``tl`` as module-level globals: @triton.jit
# compiles the function body against the enclosing module's globals, not any
# function-local imports (mirrors rope_fp32_fused/kernel.py and
# mlp_fusion/triton_gelu.py, which import triton at module scope).
try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _probe_elementwise(x_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        tl.store(y_ptr + offs, x * 2.0 + 1.0, mask=mask)
else:
    _probe_elementwise = None


def _git_output(*args):
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _sync(device):
    import torch
    torch.cuda.synchronize(device)


def report_env(device):
    import torch
    return {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else None,
        "device": str(device),
        "cudagraph_class": hasattr(torch.cuda, "CUDAGraph"),
        "graph_context": hasattr(torch.cuda, "graph"),
        "graphs_module": hasattr(torch.cuda, "graphs"),
    }


def _bitwise_summary(got, expected):
    import torch
    if torch.equal(got, expected):
        return {"bitwise_equal": True, "max_abs_diff": 0.0}
    diff = (got.float() - expected.float()).abs()
    return {
        "bitwise_equal": False,
        "max_abs_diff": float(diff.max().item()),
        "mismatch_count": int((got != expected).sum().item()),
    }


def _replay_checks(device, graph, set_inputs, eager_run, get_output, reset_output, *, replays=8):
    """Shared correctness harness: replay vs eager, determinism, input response.

    ``reset_output`` fills the output buffer with NaN before every replay so an
    empty (no-op) graph is detected: a real replay overwrites the NaN with the
    computed result, while an empty graph leaves the NaN, which then fails
    ``matches_eager`` and sets ``graph_wrote_output`` to False.
    """
    import torch

    matches_eager = True
    graph_wrote_output = True
    results = []
    checks = []
    for _ in range(replays):
        set_inputs()
        eager_run()
        _sync(device)
        expected = get_output()
        reset_output()
        graph.replay()
        _sync(device)
        got = get_output()
        if torch.isnan(got).all():
            graph_wrote_output = False
        summary = _bitwise_summary(got, expected)
        matches_eager = matches_eager and summary["bitwise_equal"]
        checks.append(summary)
        results.append(got)

    # determinism: same buffers replayed twice
    graph.replay()
    _sync(device)
    got1 = get_output()
    graph.replay()
    _sync(device)
    got2 = get_output()
    deterministic = torch.equal(got1, got2)

    # input response: the first random input differs from the last random input
    responds = not torch.equal(results[0], results[-1])

    return {
        "matches_eager": matches_eager,
        "graph_wrote_output": graph_wrote_output,
        "replay_deterministic": deterministic,
        "responds_to_input": responds,
        "replay_count": replays + 2,
        "checks": checks,
    }


def probe_gemm(device, *, warmup=10, replays=8):
    """rocBLAS GEMM capture/replay against an identical eager call."""
    import torch

    M, K, N = 256, 512, 384
    a_static = torch.randn(M, K, device=device, dtype=torch.float32)
    b_static = torch.randn(K, N, device=device, dtype=torch.float32)
    out_static = torch.empty(M, N, device=device, dtype=torch.float32)

    def gemm():
        return torch.matmul(a_static, b_static, out=out_static)

    for _ in range(warmup):
        gemm()
    _sync(device)

    graph = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    with torch.cuda.graph(graph):
        gemm()
    _sync(device)
    out = {"status": "passed", "capture_s": time.perf_counter() - t0}

    def set_inputs():
        a_static.copy_(torch.randn(M, K, device=device, dtype=torch.float32))
        b_static.copy_(torch.randn(K, N, device=device, dtype=torch.float32))

    try:
        out.update(_replay_checks(device, graph, set_inputs, gemm, lambda: out_static.clone(),
                                  lambda: out_static.fill_(float("nan")), replays=replays))

        t0 = time.perf_counter()
        for _ in range(100):
            graph.replay()
        _sync(device)
        out["replay_wall_s"] = (time.perf_counter() - t0) / 100.0

        t0 = time.perf_counter()
        for _ in range(100):
            gemm()
        _sync(device)
        out["eager_wall_s"] = (time.perf_counter() - t0) / 100.0

        if not (out["matches_eager"] and out["graph_wrote_output"] and out["replay_deterministic"] and out["responds_to_input"]):
            out["status"] = "failed"
    except BaseException as exc:
        out["status"] = "failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
    return out


def probe_triton(device, *, warmup=5, replays=8):
    """Triton HIP elementwise kernel capture against an identical eager launch."""
    import torch

    out = {"status": "passed"}
    if triton is None or _probe_elementwise is None:
        out["status"] = "failed"
        out["error"] = "triton is not available; cannot run the Triton capture probe"
        return out

    n = 4096
    BLOCK = 256
    x_static = torch.randn(n, device=device, dtype=torch.float32)
    y_static = torch.empty(n, device=device, dtype=torch.float32)

    def run():
        _probe_elementwise[(triton.cdiv(n, BLOCK),)](x_static, y_static, n, BLOCK=BLOCK)

    for _ in range(warmup):
        run()
    _sync(device)

    graph = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    with torch.cuda.graph(graph):
        run()
    _sync(device)
    out["capture_s"] = time.perf_counter() - t0

    def set_inputs():
        x_static.copy_(torch.randn(n, device=device, dtype=torch.float32))

    try:
        out.update(_replay_checks(device, graph, set_inputs, run, lambda: y_static.clone(),
                                  lambda: y_static.fill_(float("nan")), replays=replays))
        if not (out["matches_eager"] and out["graph_wrote_output"] and out["replay_deterministic"] and out["responds_to_input"]):
            out["status"] = "failed"
    except BaseException as exc:
        out["status"] = "failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
    return out


def probe_alloc_during_capture(device, *, warmup=3):
    """Diagnostic: does an in-capture allocation go to the graph pool or fail?"""
    import torch

    x_static = torch.randn(4096, device=device, dtype=torch.float32)
    out_static = torch.empty(4096, device=device, dtype=torch.float32)

    def run():
        # Same allocation shape the real FusedNewGELU performs every call.
        y = torch.empty_like(x_static)
        out_static.copy_(y + 1.0)

    for _ in range(warmup):
        run()
    _sync(device)

    graph = torch.cuda.CUDAGraph()
    out = {"status": "passed"}
    try:
        with torch.cuda.graph(graph):
            run()
        _sync(device)
        out["allocation_during_capture"] = "handled_by_graph_pool"
        out["note"] = "empty_like during capture succeeded; FusedNewGELU's internal allocation needs no refactor"
    except BaseException as exc:
        out["allocation_during_capture"] = "raises"
        out["note"] = "empty_like during capture raised; FusedNewGELU must write into a pre-allocated buffer"
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def probe_sync_during_capture(device):
    """Negative control: a host sync (.item()) must raise during capture.

    The .item() raises before any kernel is recorded, so the graph is empty and
    PyTorch emits a benign "CUDA Graph is empty" warning on capture_end; that
    warning is suppressed here because it is the expected outcome, not a failure.
    """
    import warnings

    import torch

    x_static = torch.randn(8, device=device, dtype=torch.float32)
    graph = torch.cuda.CUDAGraph()
    out = {"status": "passed"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.cuda.graph(graph):
                _ = x_static[0].item()  # forces host-device sync
        _sync(device)
        out["sync_during_capture"] = "did_not_raise"
        out["note"] = "unexpected: .item() inside capture did not raise; capture may not be active"
        out["status"] = "failed"
    except BaseException as exc:
        out["sync_during_capture"] = "raised"
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def probe_real_mlp(device, *, warmup=5, replays=8):
    """Stage 2: capture the real ProGenMLP chain (random weights, no full model)."""
    import json

    import torch

    out = {"status": "passed"}
    try:
        from models.progen.configuration_progen import ProGenConfig
        from models.progen.modeling_progen import ProGenMLP
        from mlp_fusion.gelu import FusedNewGELU
    except BaseException as exc:
        out["status"] = "failed"
        out["error"] = f"model/mlp import failed: {type(exc).__name__}: {exc}"
        return out

    cfg = json.loads((ROOT / "progen2/checkpoints/progen2-medium/config.json").read_text(encoding="utf-8"))
    config = ProGenConfig(**cfg)
    mlp = ProGenMLP(4 * config.n_embd, config).eval().to(device)
    mlp.act = FusedNewGELU(mlp.act).eval()

    b = 1
    x_static = torch.randn(b, 1, config.n_embd, device=device, dtype=torch.float32)
    out_static = torch.empty(b, 1, config.n_embd, device=device, dtype=torch.float32)

    def run():
        # FusedNewGELU refuses to run with autograd enabled; the real generate()
        # path executes under torch.inference_mode(), mirror that here.
        with torch.no_grad():
            return mlp(x_static)

    for _ in range(warmup):
        out_static.copy_(run())
    _sync(device)

    graph = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    with torch.cuda.graph(graph):
        out_static.copy_(run())
    _sync(device)
    out["capture_s"] = time.perf_counter() - t0

    def eager_run():
        out_static.copy_(run())

    def set_inputs():
        x_static.copy_(torch.randn(b, 1, config.n_embd, device=device, dtype=torch.float32))

    try:
        out.update(_replay_checks(device, graph, set_inputs, eager_run, lambda: out_static.clone(),
                                  lambda: out_static.fill_(float("nan")), replays=replays))

        # Separate inherent rocBLAS GEMM noise from graph-introduced noise: run
        # the same input through eager twice and compare bitwise.
        x_static.copy_(torch.randn(b, 1, config.n_embd, device=device, dtype=torch.float32))
        eager_run()
        _sync(device)
        eager1 = out_static.clone()
        eager_run()
        _sync(device)
        eager2 = out_static.clone()
        out["eager_deterministic"] = bool(torch.equal(eager1, eager2))
        out["eager_vs_eager_max_abs_diff"] = float((eager1 - eager2).abs().max().item())

        # The capability question is whether capture/replay executes; bitwise
        # equality is reported separately and interpreted against eager noise.
        out["capture_works"] = bool(out["graph_wrote_output"] and out["responds_to_input"])
        if not out["capture_works"]:
            out["status"] = "failed"
    except BaseException as exc:
        out["status"] = "failed"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scope", choices=("primitive", "mlp"), default="primitive")
    parser.add_argument("--output-root", default=str(ROOT / "data" / "hip-graph-probe"))
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    result = {
        "purpose": "hip_graph_capability_probe_not_benchmark",
        "scope": args.scope,
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_branch": _git_output("branch", "--show-current"),
        "git_status": _git_output("status", "--short", "--branch"),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "env": report_env(device),
        "probes": {},
        "status": "running",
    }

    def save():
        (output_root / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError("This probe requires a DCU PyTorch HIP environment with a cuda device")

        probes = {}
        if args.scope == "primitive":
            probe_fns = (("gemm", probe_gemm), ("triton", probe_triton),
                         ("alloc_during_capture", probe_alloc_during_capture),
                         ("sync_during_capture", probe_sync_during_capture))
        else:
            probe_fns = (("real_mlp", probe_real_mlp),)
        for name, fn in probe_fns:
            try:
                probes[name] = fn(device)
            except BaseException as exc:
                probes[name] = {"status": "failed",
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc()}
        result["probes"] = probes

        failed = [name for name, p in probes.items() if p.get("status") != "passed"]
        result["status"] = "failed" if failed else "passed"
        result["failed_probes"] = failed
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        print(f"Saved probe: {output_root / 'result.json'}", flush=True)
        print(json.dumps({"status": result["status"], "failed_probes": result.get("failed_probes", []),
                          "env": result["env"]}, ensure_ascii=False, indent=2), flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
