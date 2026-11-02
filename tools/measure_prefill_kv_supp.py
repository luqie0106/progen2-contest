#!/usr/bin/env python3
"""Supplementary closure checks for graph-prefill-kv-direct (lcr CONDITIONAL_ACCEPT).

Section A (lcr P1-3): CPU dispatch overhead + device time + kernel count of the 54
                       prefill copies (Profiler runs in a SEPARATE diagnostic pass,
                       not the official benchmark), plus source/target layout stride
                       and static-buffer addresses (lcr items 2 & 7).
Section B (lcr P1-5): no-explicit-reset consecutive-request independence:
                       - same input twice, no reset  -> both must match reference
                       - warmup input then real input, no reset -> second must match reference

Non-invasive; does not modify full_step_graph/solution.py. DCU HIP only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submission", default="full_step_graph")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load", action="append", help="load id (default: load4_b4_l512_g64)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default=None)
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
    selected = set(args.load or ["load4_b4_l512_g64"])
    unknown = selected - {str(l["id"]) for l in loads}
    if unknown:
        raise SystemExit(f"unknown load ids: {sorted(unknown)}")

    submission = Path(args.submission).expanduser().resolve()
    solution = contest.load_solution(submission, assets / "checkpoints" / "progen2-medium",
                                     tokenizer_path, device)

    result = {
        "purpose": "diagnostic_prefill_kv_supplementary_closure",
        "submission": str(submission),
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "hip": torch.version.hip,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "loads": [],
    }

    for load in loads:
        load_id = str(load["id"])
        if load_id not in selected:
            continue
        batch = int(load["batch_size"]); length = int(load["prefix_tokens"]); tokens = int(load["new_tokens"])
        prefixes = load["prefixes"]; warmup_prefixes = load["warmup_prefixes"]
        reference = load["reference_outputs"]

        for _ in range(args.warmup):
            solution.reset()
            solution.generate(warmup_prefixes, tokens)
        torch.cuda.synchronize()

        encoded = [tokenizer.encode(p).ids for p in prefixes]
        assert len(encoded) == batch and all(len(r) == length for r in encoded), "encoded prefix mismatch"

        row = {"load_id": load_id, "batch_size": batch, "prefix_tokens": length, "new_tokens": tokens}

        def run_prefill():
            current = torch.tensor(encoded, dtype=torch.long, device=device)
            with solution._math():
                return solution.model(input_ids=current, use_cache=True,
                                      output_attentions=False,
                                      output_hidden_states=False, return_dict=True)

        # ---- Section A1: CPU dispatch (enqueue only, no GPU sync) ----
        solution.reset()
        with torch.cuda.device(device), torch.inference_mode():
            prefill_out = run_prefill()
            t0 = time.perf_counter()
            for layer, (k, v) in enumerate(prefill_out.past_key_values):
                solution._keys[layer][:, :, :length].copy_(k)
                solution._values[layer][:, :, :length].copy_(v)
            cpu_dispatch_ms = (time.perf_counter() - t0) * 1000.0
            torch.cuda.synchronize()
        row["copy_cpu_dispatch_ms"] = round(cpu_dispatch_ms, 4)
        row["copy_cpu_dispatch_note"] = "perf_counter around 54 copy_ enqueues (no sync) = enqueue/dispatch/launch only"
        del prefill_out

        # ---- Section A2: device time (HIP event) ----
        solution.reset()
        with torch.cuda.device(device), torch.inference_mode():
            prefill_out = run_prefill()
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            for layer, (k, v) in enumerate(prefill_out.past_key_values):
                solution._keys[layer][:, :, :length].copy_(k)
                solution._values[layer][:, :, :length].copy_(v)
            e.record(); torch.cuda.synchronize()
            row["copy_device_ms"] = round(s.elapsed_time(e), 4)
        del prefill_out

        # ---- Section A3: kernel count via profiler (separate diagnostic pass) ----
        solution.reset()
        with torch.cuda.device(device), torch.inference_mode():
            prefill_out = run_prefill()
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for layer, (k, v) in enumerate(prefill_out.past_key_values):
                    solution._keys[layer][:, :, :length].copy_(k)
                    solution._values[layer][:, :, :length].copy_(v)
            torch.cuda.synchronize()
            keys = prof.key_averages()
            row["profiler_total_kernel_count"] = int(sum(ev.count for ev in keys))
            row["profiler_kernels"] = [
                {"key": ev.key, "count": int(ev.count),
                 "device_ms": round(ev.self_device_time_total / 1000.0, 4)}
                for ev in keys
            ]
        del prefill_out

        # ---- Section A4: layout stride + buffer address (lcr items 2 & 7) ----
        solution.reset()
        with torch.cuda.device(device), torch.inference_mode():
            prefill_out = run_prefill()
            k0, v0 = prefill_out.past_key_values[0]
            row["kv_layout"] = {
                "n_layers": len(prefill_out.past_key_values),
                "source_layer0": {
                    "k_shape": list(k0.shape), "k_stride": list(k0.stride()),
                    "k_contiguous": bool(k0.is_contiguous()),
                    "v_shape": list(v0.shape), "v_stride": list(v0.stride()),
                    "v_contiguous": bool(v0.is_contiguous()),
                },
                "target_layer0": {
                    "k_shape": list(solution._keys[0].shape), "k_stride": list(solution._keys[0].stride()),
                    "k_contiguous": bool(solution._keys[0].is_contiguous()),
                    "v_shape": list(solution._values[0].shape), "v_stride": list(solution._values[0].stride()),
                    "v_contiguous": bool(solution._values[0].is_contiguous()),
                },
                "key_ptr": [solution._keys[i].data_ptr() for i in range(len(solution._keys))],
                "value_ptr": [solution._values[i].data_ptr() for i in range(len(solution._values))],
            }
        del prefill_out

        # ---- Section B: no-reset independence (lcr P1-5) ----
        solution.reset()
        out1 = solution.generate(prefixes, tokens)
        out2 = solution.generate(prefixes, tokens)  # NO reset; relies on defensive self-clear
        row["no_reset_same_input"] = {
            "first_matches_ref": out1 == reference,
            "second_matches_ref": out2 == reference,
            "first_equals_second": out1 == out2,
        }

        solution.reset()
        solution.generate(warmup_prefixes, tokens)
        out_p = solution.generate(prefixes, tokens)  # NO reset after a different input
        row["no_reset_cross_input"] = {"second_matches_ref": out_p == reference}

        result["loads"].append(row)
        print(f"[{load_id}] cpu_dispatch={row['copy_cpu_dispatch_ms']}ms "
              f"device={row['copy_device_ms']}ms kernel_total={row['profiler_total_kernel_count']} "
              f"no_reset_same={row['no_reset_same_input']} no_reset_cross={row['no_reset_cross_input']}", flush=True)

    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
