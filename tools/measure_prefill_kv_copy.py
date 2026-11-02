#!/usr/bin/env python3
"""Non-invasive Prefill->static-KV copy cost measurement for full_step_graph.

Reads public_cases.json, loads full_step_graph.Solution, then per load reports:
  - total_wall_ms : wall-clock of a full generate()+synchronize (matches benchmark)
  - copy_gpu_ms   : GPU time of the 54 per-layer copy_ (past_key_values -> static KV)
  - zero_gpu_ms   : GPU time of _clear() full zeroing (record only; OUT of official timing)
  - copy_share_pct: copy_gpu / total_wall * 100

copy_share_pct is the LOCAL upper bound of the gain from eliminating only the 54
copies (lcr P0-2: not the overall direct-write/fusion gain, which may differ). It does NOT modify
full_step_graph/solution.py; it reproduces the exact prefill+copy by driving the
loaded Solution's own model and static buffers.

Requires the DCU HIP environment (like tools/benchmark_inference.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def git_rev(*args: str):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submission", default="full_step_graph")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load", action="append", help="load id; repeat to select several (default: all)")
    ap.add_argument("--repeat", type=int, default=5, help="measured iterations per load (default 5)")
    ap.add_argument("--warmup", type=int, default=3, help="warmup calls per load (default 3)")
    ap.add_argument("--out", default=None, help="write JSON result to this path")
    args = ap.parse_args()

    contest.configure_runtime()
    import torch
    from tokenizers import Tokenizer

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("requires a DCU PyTorch HIP environment")

    assets = ROOT / "progen2"
    tokenizer_path = assets / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    loads = json.loads((ROOT / "public_test_data" / "public_cases.json").read_text(encoding="utf-8"))["loads"]
    selected = set(args.load or [])
    unknown = selected - {str(l["id"]) for l in loads}
    if unknown:
        raise SystemExit(f"unknown load ids: {sorted(unknown)}")

    submission = Path(args.submission).expanduser().resolve()
    solution = contest.load_solution(submission, assets / "checkpoints" / "progen2-medium",
                                     tokenizer_path, device)

    identity = {
        "git_commit": git_rev("rev-parse", "HEAD"),
        "git_branch": git_rev("branch", "--show-current"),
        "git_status": git_rev("status", "--short", "--branch"),
        "solution_py_sha256": sha256_file(submission / "solution.py"),
        "kernel_py_sha256": sha256_file(submission / "kernel.py"),
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "hip": torch.version.hip,
    }

    result = {
        "purpose": "diagnostic_prefill_kv_copy_measurement",
        "submission": str(submission),
        "identity": identity,
        "repeat": args.repeat, "warmup": args.warmup,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "loads": [],
    }

    def ev_ms(fn):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e)

    for load in loads:
        load_id = str(load["id"])
        if selected and load_id not in selected:
            continue
        batch = int(load["batch_size"]); length = int(load["prefix_tokens"]); tokens = int(load["new_tokens"])
        prefixes = load["prefixes"]; warmup_prefixes = load["warmup_prefixes"]

        # warmup: trigger _allocate + _capture, warm the device
        for _ in range(args.warmup):
            solution.reset()
            solution.generate(warmup_prefixes, tokens)
        torch.cuda.synchronize()

        encoded = [tokenizer.encode(p).ids for p in prefixes]
        assert len(encoded) == batch and all(len(r) == length for r in encoded), "encoded prefix mismatch"

        row = {"load_id": load_id, "batch_size": batch, "prefix_tokens": length,
               "new_tokens": tokens, "total_wall_ms": [], "copy_gpu_ms": [], "zero_gpu_ms": []}

        for _ in range(args.repeat):
            # total: wall-clock like the benchmark (generate + synchronize)
            solution.reset()
            contest.synchronize(device, torch)
            t0 = time.perf_counter()
            solution.generate(prefixes, tokens)
            contest.synchronize(device, torch)
            row["total_wall_ms"].append((time.perf_counter() - t0) * 1000.0)

            # isolated copy: prefill then GPU-time the 54 copy_ loop
            solution.reset()
            with torch.cuda.device(device), torch.inference_mode():
                current = torch.tensor(encoded, dtype=torch.long, device=device)
                with solution._math():
                    prefill_out = solution.model(input_ids=current, use_cache=True,
                                                 output_attentions=False,
                                                 output_hidden_states=False, return_dict=True)

                def do_copy():
                    for layer, (k, v) in enumerate(prefill_out.past_key_values):
                        solution._keys[layer][:, :, :length].copy_(k)
                        solution._values[layer][:, :, :length].copy_(v)

                row["copy_gpu_ms"].append(ev_ms(do_copy))
            del prefill_out

            # zeroing (record only; OUT of official timing); reset() wraps _clear() in inference_mode
            row["zero_gpu_ms"].append(ev_ms(lambda: solution.reset()))

        def st(xs):
            return {"min": round(min(xs), 4), "median": round(statistics.median(xs), 4),
                    "max": round(max(xs), 4)}

        tot = st(row["total_wall_ms"]); cop = st(row["copy_gpu_ms"]); zer = st(row["zero_gpu_ms"])
        share = cop["median"] / tot["median"] * 100.0 if tot["median"] else 0.0
        row["summary"] = {"total_wall_ms": tot, "copy_gpu_ms": cop, "zero_gpu_ms": zer,
                          "copy_share_pct": round(share, 4)}
        result["loads"].append(row)
        print(f"[{load_id}] total={tot['median']}ms copy={cop['median']}ms "
              f"zero={zer['median']}ms copy_share={share:.4f}%", flush=True)

    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
