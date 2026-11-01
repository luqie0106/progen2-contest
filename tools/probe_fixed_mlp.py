#!/usr/bin/env python3
"""Untimed fixed actual layer-0 MLP input, with full-B8 stage and operator replays."""
import argparse
import hashlib
import inspect
import os
from pathlib import Path
import subprocess

import torch
from diagnose_precision import ROOT, capture, write_json
import public_test as contest
from probe_fixed_attention import pack, restore
from repeat_precision_point import digest, read
from run_storage import create_run_dir, set_run_permissions


def value_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def parameters(module):
    return {name: {"tensor": pack(value), "sha256": value_hash(value)} for name, value in module.named_parameters()}


def run_stages(module, value):
    observed, hooks = {}, []
    hooks.append(module.fc_in.register_forward_hook(lambda m, x, y: observed.update(fc_in=pack(y))))
    hooks.append(module.fc_out.register_forward_pre_hook(lambda m, x: observed.update(gelu=pack(x[0]))))
    hooks.append(module.fc_out.register_forward_hook(lambda m, x, y: observed.update(fc_out=pack(y))))
    try:
        result = module(value)
        observed["output"] = pack(result)
        return result, observed
    finally:
        for hook in hooks:
            hook.remove()


def replay(module, snapshot, repeats, warmup):
    if module.training or module.dropout.training:
        raise ValueError("MLP/dropout must be eval")
    device = module.fc_in.weight.device
    x = restore(snapshot["input"], device)
    for _ in range(warmup):
        module(x)
    pipeline = []
    for _ in range(repeats):
        _, stages = run_stages(module, x)
        pipeline.append(stages)
    # Each operator also receives a frozen input, separating propagation from local changes.
    frozen_inputs = {"fc_in": x, "gelu": restore(snapshot["live"]["fc_in"], device),
                     "fc_out": restore(snapshot["live"]["gelu"], device)}
    operators = {}
    for name, call in (("fc_in", module.fc_in), ("gelu", module.act), ("fc_out", module.fc_out)):
        fixed = frozen_inputs[name]
        for _ in range(warmup):
            call(fixed)
        operators[name] = [pack(call(fixed)) for _ in range(repeats)]
        if not torch.equal(fixed.cpu(), (snapshot["input"] if name == "fc_in" else snapshot["live"]["fc_in" if name == "gelu" else "gelu"])["values"]):
            raise ValueError(f"Input mutated: {name}")
    return {"pipeline": pipeline, "operators": operators,
            "replay_input_layout": {k: v for k, v in pack(x).items() if k != "values"},
            "operator_input_layouts": {n: {k: v for k, v in pack(t).items() if k != "values"} for n, t in frozen_inputs.items()}}


def summary(snapshot, results):
    def metric(values, live):
        first = values[0]["values"]
        if any(v["values"].shape != first.shape or v["values"].dtype != first.dtype or not torch.isfinite(v["values"]).all() for v in values):
            raise ValueError("Invalid replay output")
        return {"repeats": len(values), "different_from_first": sum(not torch.equal(v["values"], first) for v in values),
                "max_difference_from_first": max(float((v["values"].double()-first.double()).abs().max()) for v in values),
                "different_from_live": sum(not torch.equal(v["values"], live["values"]) for v in values),
                "max_difference_from_live": max(float((v["values"].double()-live["values"].double()).abs().max()) for v in values)}
    pipeline = {name: metric([row[name] for row in results["pipeline"]], snapshot["live"][name])
                for name in ("fc_in", "gelu", "fc_out", "output")}
    operators = {name: metric(values, snapshot["live"][name]) for name, values in results["operators"].items()}
    return {"pipeline": pipeline, "fixed_operators": operators,
            "first_varying_pipeline_boundary": next((name for name, row in pipeline.items() if row["different_from_first"]), None)}


def check(run):
    if read(run / "metadata.json")["status"] != "completed":
        raise ValueError("Run incomplete")
    snap = torch.load(run / "snapshot.pt", map_location="cpu", weights_only=False)
    result = torch.load(run / "replays.pt", map_location="cpu", weights_only=False)
    meta = read(run / "metadata.json")
    if snap["input"]["shape"][0] != meta["source_config"]["load"]["batch_size"]:
        raise ValueError("Truncated input batch")
    for param in snap["parameters"].values():
        if value_hash(param["tensor"]["values"]) != param["sha256"]:
            raise ValueError("Saved parameter hash mismatch")
    if value_hash(snap["input"]["values"]) != snap["input_sha256"]:
        raise ValueError("Input hash mismatch")
    if meta["parameter_hashes_before"] != meta["parameter_hashes_after"] or meta["parameter_hashes_before"] != {n:p["sha256"] for n,p in snap["parameters"].items()}:
        raise ValueError("Parameter hashes changed")
    if len(result["pipeline"]) != meta["repeats"] or any(len(v) != meta["repeats"] for v in result["operators"].values()):
        raise ValueError("Repeat count mismatch")
    if summary(snap, result) != read(run / "summary.json"):
        raise ValueError("Saved summary mismatch")
    print("FIXED_MLP_CHECK_PASSED (saved evidence only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        check(args.check)
        return
    if args.source_run is None or args.output_root is None or args.repeats < 2 or args.warmup < 0:
        parser.error("source-run/output-root required, repeats>=2, warmup>=0")
    contest.configure_runtime()
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()
    if status:
        raise ValueError("Lock a clean checkout before running")
    source = args.source_run.resolve()
    old = read(source / "config.json")
    if read(source / "metadata.json")["status"] != "completed" or digest(source / "reference_capture.pt") != old["reference_sha256"]:
        raise ValueError("Invalid source reference")
    run = create_run_dir(args.output_root.resolve(), ROOT)
    metadata = {"status": "running", "purpose": "untimed_fixed_actual_layer0_mlp", "source_run": str(source),
                "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                "repeats": args.repeats, "warmup": args.warmup, "source_config": old,
                "torch": torch.__version__, "hip": torch.version.hip, "scope": "attn", "dtype": "fp16"}
    hooks = []
    try:
        os.environ["PROGEN_QUANT_SCOPE"], os.environ["PROGEN_QUANT_DTYPE"] = "attn", "fp16"
        assets = Path(old["assets"])
        solution = contest.load_solution(ROOT / "quant_components", assets / "checkpoints/progen2-medium", assets / "tokenizer.json", old["device"])
        metadata["device_name"] = torch.cuda.get_device_name(solution.device)
        for key in ("torch", "hip", "device_name"):
            if metadata[key] != read(source / "reference_metadata.json")[key]:
                raise ValueError(f"Reference environment mismatch: {key}")
        module = solution.model.transformer.h[0].mlp
        metadata["module_path"] = "transformer.h.0.mlp"
        metadata["module_source_sha256"] = digest(Path(inspect.getfile(type(module))))
        metadata["activation"] = repr(module.act)
        metadata["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        before = parameters(module)
        metadata["parameter_hashes_before"] = {n:p["sha256"] for n,p in before.items()}
        if any(p["tensor"]["dtype"] != "torch.float32" for p in before.values()):
            raise ValueError("Expected the original FP32 MLP parameters")
        reference = torch.load(source / "reference_capture.pt", map_location="cpu", weights_only=False)[str(old["load"]["id"])]["free"]
        step, snapshot = [0], {}
        hooks.append(solution.model.register_forward_pre_hook(lambda *unused: step.__setitem__(0, step[0]+1)))
        def input_hook(m, values):
            if step[0] == old["position"]:
                if snapshot or values[0].shape[0] != old["load"]["batch_size"]:
                    raise ValueError("Unexpected MLP invocation or batch")
                snapshot["input"] = pack(values[0])
        hooks.append(module.register_forward_pre_hook(input_hook))
        def stage_hook(name, value):
            if step[0] == old["position"]:
                snapshot.setdefault("live", {})[name] = pack(value)
        hooks.append(module.fc_in.register_forward_hook(lambda m, x, y: stage_hook("fc_in", y)))
        hooks.append(module.fc_out.register_forward_pre_hook(lambda m, x: stage_hook("gelu", x[0])))
        hooks.append(module.fc_out.register_forward_hook(lambda m, x, y: stage_hook("fc_out", y)))
        hooks.append(module.register_forward_hook(lambda m, x, y: stage_hook("output", y)))
        generation = capture(solution, old["load"]["prefixes"], old["position"], reference["tokens"][:old["position"]])
        for hook in hooks:
            hook.remove()
        hooks.clear()
        snapshot["parameters"] = before
        snapshot["input_sha256"] = value_hash(snapshot["input"]["values"])
        with torch.inference_mode():
            results = replay(module, snapshot, args.repeats, args.warmup)
        after = parameters(module)
        metadata["parameter_hashes_after"] = {n:p["sha256"] for n,p in after.items()}
        if {n:p["sha256"] for n,p in before.items()} != {n:p["sha256"] for n,p in after.items()}:
            raise ValueError("MLP parameters changed")
        torch.save(snapshot, run / "snapshot.pt")
        torch.save(results, run / "replays.pt")
        torch.save(generation, run / "generation_capture.pt")
        stats = summary(snapshot, results)
        write_json(run / "summary.json", stats)
        print(stats, flush=True)
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for hook in hooks:
            hook.remove()
        write_json(run / "metadata.json", metadata)
        set_run_permissions(run)
        print(f"Saved fixed MLP: {run}", flush=True)


if __name__ == "__main__":
    main()
