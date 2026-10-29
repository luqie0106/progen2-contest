#!/usr/bin/env python3
"""Probe real Decode operands with full-request KV capacity; not a Benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

from run_storage import create_run_dir, set_run_permissions
from validate_kv_cache import source_state

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def tensor_info(value):
    return dict(shape=list(value.shape), stride=list(value.stride()),
                contiguous=value.is_contiguous(), storage_offset=value.storage_offset(),
                dtype=str(value.dtype), device=str(value.device))


def operations(torch, query, key, value, weights):
    packed_key, packed_value = key.contiguous(), value.contiguous()

    def packed_pair():
        k, v = key.contiguous(), value.contiguous()
        return torch.matmul(query, k.transpose(-1, -2)), torch.matmul(weights, v)

    return {
        "original_QK": lambda: torch.matmul(query, key.transpose(-1, -2)),
        "packed_QK": lambda: torch.matmul(query, packed_key.transpose(-1, -2)),
        "original_AV": lambda: torch.matmul(weights, value),
        "packed_AV": lambda: torch.matmul(weights, packed_value),
        "pack_KV": lambda: (key.contiguous(), value.contiguous()),
        "original_QK_AV": lambda: (torch.matmul(query, key.transpose(-1, -2)), torch.matmul(weights, value)),
        "packed_QK_AV_including_pack": packed_pair,
    }


def measure(torch, operation, device, repeat):
    for _ in range(10):
        result = operation()
    torch.cuda.synchronize(device)
    wall, spans = [], []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        begun = time.perf_counter()
        start.record()
        result = operation()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - begun) * 1e6)
        spans.append(start.elapsed_time(end) * 1000)
    return dict(synchronized_wall_us=wall, device_event_span_us=spans,
                median_wall_us=statistics.median(wall), median_event_span_us=statistics.median(spans))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", choices=("rope_cache", "kv_rope"), required=True)
    parser.add_argument("--load", default="load2_b8_l32_g256")
    parser.add_argument("--repeat", type=positive, default=30)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output-root", default=str(ROOT / "data/kv-layout"))
    args = parser.parse_args()
    import public_test as contest
    contest.configure_runtime()
    import torch
    from profile_inference import write_events, write_device_events

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("This probe requires the real DCU/HIP environment")
    torch.cuda.set_device(device)
    loads = json.loads((ROOT / "public_test_data/public_cases.json").read_text())["loads"]
    load = next((item for item in loads if item["id"] == args.load), None)
    if load is None:
        parser.error("Unknown load")
    run = create_run_dir(Path(args.output_root).expanduser().resolve(), ROOT)
    result = dict(purpose="isolated_real_decode_layout_not_benchmark", status="running",
                  source=source_state(), options=vars(args), samples=[],
                  torch=torch.__version__, hip=torch.version.hip,
                  device_name=torch.cuda.get_device_name(device), cpu_threads=torch.get_num_threads(),
                  timing_note="Event spans include host submission gaps; not pure kernel duration. "
                  "Synchronized wall includes timing/synchronization overhead. Compare with CSV/Trace. "
                  "Paired MatMuls use captured weights and exclude softmax; not full Attention timing.")

    def save():
        (run / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Layout output: {run}", flush=True)
    save()
    try:
        assets = ROOT / "progen2"
        solution = contest.load_solution(ROOT / args.submission, assets / "checkpoints/progen2-medium",
                                         assets / "tokenizer.json", args.device)
        result["model_metadata"] = solution.metadata
        tokens = int(load["new_tokens"])
        solution.generate(load["warmup_prefixes"], tokens)
        solution.reset()
        targets = {1, (tokens - 1) // 2, tokens - 1}
        captures = {}
        attention = solution.model.transformer.h[0].attn
        original = attention._attn
        step = 0

        def capture(query, key, value, *rest, **kwargs):
            nonlocal step
            output = original(query, key, value, *rest, **kwargs)
            if step in targets:
                # Keep original aliases/strides. Future Decode only appends;
                # never start another generate before these probes finish.
                captures[step] = (query, key, value, output[1])
            step += 1
            return output

        attention._attn = capture
        try:
            outputs = solution.generate(load["prefixes"], tokens)
        finally:
            attention._attn = original
        outputs = contest.validate_outputs(outputs, int(load["batch_size"]), tokens)
        same = sum(a == b for actual, expected in zip(outputs, load["reference_outputs"])
                   for a, b in zip(actual, expected))
        result["generation_consistency"] = dict(same=same, total=int(load["batch_size"]) * tokens)
        if same != int(load["batch_size"]) * tokens:
            raise RuntimeError("Full generation mismatch; layout timings cannot establish correctness")
        if set(captures) != targets:
            raise RuntimeError("Did not capture every requested Decode position")
        with torch.inference_mode():
            for position, (query, key, value, weights) in sorted(captures.items()):
                row = dict(decode_step=position, query=tensor_info(query), key=tensor_info(key),
                           value=tensor_info(value), weights=tensor_info(weights), timings={})
                buffer = getattr(attention, "kv_key_buffer", None)
                row["allocated_key_buffer"] = tensor_info(buffer) if buffer is not None else None
                result["samples"].append(row)
                tests = operations(torch, query, key, value, weights)
                for left, right in (("original_QK", "packed_QK"), ("original_AV", "packed_AV")):
                    difference = (tests[left]() - tests[right]()).abs().max().item()
                    row[left + "_max_abs_vs_packed"] = difference
                for name, operation in tests.items():
                    row["timings"][name] = measure(torch, operation, device, args.repeat)
                labels = {f"layout.{name}" for name in tests}
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for name, operation in tests.items():
                        for _ in range(3):
                            with torch.profiler.record_function(f"layout.{name}"):
                                operation()
                    torch.cuda.synchronize(device)
                prefix = run / f"decode-{position}"
                averages = [event for event in prof.key_averages() if not (
                    str(event.device_type).split(".")[-1].upper() in {"CUDA", "HIP"}
                    and event.key in labels)]
                write_events(prefix.with_suffix(".ops.csv"), averages)
                row["device_activities"] = write_device_events(
                    prefix.with_suffix(".device.csv"), prof.events(), labels)
                if not row["device_activities"]["device_activity_count"]:
                    raise RuntimeError("No device activities captured")
                if args.trace:
                    prof.export_chrome_trace(str(prefix.with_suffix(".trace.json")))
                print(f"Decode {position}: T={key.shape[-2]}, stride={key.stride()}, "
                      f"contiguous={key.is_contiguous()}", flush=True)
                save()
        if source_state() != result["source"]:
            raise RuntimeError("Source changed during probe")
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        save()
        set_run_permissions(run)
        print(f"Layout output: {run}", flush=True)


if __name__ == "__main__":
    main()
