#!/usr/bin/env python3
"""Untimed fixed full-batch Attention operands; selected-layer pilot, not a benchmark."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess

import torch
from diagnose_precision import ROOT, capture, write_json
import public_test as contest
from repeat_precision_point import digest, read
from run_storage import create_run_dir, set_run_permissions


def pack(tensor):
    if tensor is None:
        return None
    return {"values": tensor.detach().cpu().contiguous().clone(), "shape": list(tensor.shape),
            "stride": list(tensor.stride()), "storage_offset": tensor.storage_offset(),
            "dtype": str(tensor.dtype), "device": str(tensor.device), "pointer_mod256": tensor.data_ptr() % 256}


def restore(packed, device):
    if packed is None:
        return None
    shape, stride, offset = packed["shape"], packed["stride"], packed["storage_offset"]
    if any(s < 0 for s in stride):
        raise ValueError("Negative strides unsupported")
    size = offset + 1 + sum((n - 1) * s for n, s in zip(shape, stride))
    base = torch.empty(size, dtype=packed["values"].dtype, device=device)
    value = base.as_strided(shape, stride, offset)
    value.copy_(packed["values"])
    return value


def observe_matmuls(call):
    """Single-threaded diagnostic scope; restore the global callable even on failure."""
    original = torch.matmul
    calls = []
    def observed(a, b, *args, **kwargs):
        inputs = [pack(a), pack(b)]
        output = original(a, b, *args, **kwargs)
        calls.append({"inputs": inputs, "output": pack(output)})
        return output
    torch.matmul = observed
    try:
        result = call()
    finally:
        torch.matmul = original
    if len(calls) != 2:
        raise ValueError(f"Expected exactly QK and AV matmuls, observed {len(calls)}")
    return result, calls


def series(call, repeats, warmup):
    for _ in range(warmup):
        call()
    outputs = []
    for _ in range(repeats):
        result = call()
        result = result if isinstance(result, tuple) else (result,)
        outputs.append([value.detach().cpu().contiguous().clone() for value in result])
    return outputs


def capture_operands(module, original, args):
    if module.training or module.attn_dropout.training:
        raise ValueError("Attention/dropout must be in eval mode")
    parameters = inspect.signature(original).parameters
    if "_dtype" not in parameters or parameters["_dtype"].default != torch.float16:
        raise ValueError("Requires the component-isolated FP16 Attention implementation")
    inputs = [pack(value) for value in args]
    device = args[0].device
    q_len, k_len = args[0].shape[-2], args[1].shape[-2]
    mask = pack(module.bias[:, :, k_len-q_len:k_len, :k_len])
    masked_bias = pack(module.masked_bias)
    # Capture the exact live call once, including operands after conversion/transposition.
    live_output, operations = observe_matmuls(lambda: original(*args))
    record = {"inputs": inputs, "causal_mask": mask, "masked_bias": masked_bias,
              "scale_attn": float(module.scale_attn), "effective_divisor": float(parameters["_divisor"].default),
              "live_operations": operations, "live_output": [pack(t) for t in live_output]}
    return live_output, record


def replay(module, original, record, repeats, warmup):
    inputs = record["inputs"]
    device = module.bias.device
    fixed = [restore(value, device) for value in inputs]
    q_len, k_len = fixed[0].shape[-2], fixed[1].shape[-2]
    stages = {}
    with torch.inference_mode():
        stages["pipeline_fp16"] = series(lambda: original(*fixed), repeats, warmup)
        # Same quantization function, fixed FP32 Q/K/V, operands set to FP32.
        # This is not the separately loaded baseline implementation.
        control_output, control_ops = observe_matmuls(lambda: original(*fixed, _dtype=torch.float32))
        stages["pipeline_fp32_operand_control"] = series(lambda: original(*fixed, _dtype=torch.float32), repeats, warmup)
        for label, operations_for_mode in (("fp16", record["live_operations"]), ("fp32", control_ops)):
            for name, operation in zip(("qk", "av"), operations_for_mode):
                a, b = [restore(value, device) for value in operation["inputs"]]
                stages[f"{name}_{label}"] = series(lambda a=a, b=b: torch.matmul(a, b), repeats, warmup)
    for value, packed in zip(fixed, inputs):
        if value is not None and not torch.equal(value.cpu(), packed["values"]):
            raise ValueError("Fixed Attention inputs were mutated")
    if not torch.equal(module.bias[:, :, k_len-q_len:k_len, :k_len].cpu(), record["causal_mask"]["values"]) or not torch.equal(module.masked_bias.cpu(), record["masked_bias"]["values"]):
        raise ValueError("Attention mask state mutated")
    record.update(control_operations=control_ops, control_output=[pack(t) for t in control_output],
                  replay_layout=[None if t is None else {"shape": list(t.shape), "stride": list(t.stride()),
                                 "storage_offset": t.storage_offset(), "dtype": str(t.dtype),
                                 "pointer_mod256": t.data_ptr() % 256} for t in fixed], stages=stages)
    return record


def probe(module, original, args, repeats, warmup):
    output, record = capture_operands(module, original, args)
    return output, replay(module, original, record, repeats, warmup)


def summarize(record):
    result = {}
    for stage, outputs in record["stages"].items():
        components = []
        for index, first in enumerate(outputs[0]):
            if not all(torch.isfinite(output[index]).all() for output in outputs):
                raise ValueError("Nonfinite probe output")
            differences = [output[index].double() - first.double() for output in outputs]
            components.append({"shape": list(first.shape), "dtype": str(first.dtype),
                               "different_from_first": sum(bool((delta != 0).any()) for delta in differences),
                               "max_absolute_difference_from_first": max(float(delta.abs().max()) for delta in differences)})
        result[stage] = {"repeats": len(outputs), "components": components}
    return result


def check_saved(run):
    meta = read(run / "metadata.json")
    if meta["status"] != "completed":
        raise ValueError("Run incomplete")
    config = read(run / "config.json")["source_config"]
    if digest(run / "reference_capture.pt") != config["reference_sha256"]:
        raise ValueError("Reference hash mismatch")
    reference = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)[str(config["load"]["id"])]["free"]
    generation = torch.load(run / "generation_capture.pt", map_location="cpu", weights_only=False)
    tokens = reference["tokens"][:config["position"]]
    if not torch.equal(generation["tokens"], tokens):
        raise ValueError("Generation did not use the fixed reference tokens")
    if generation["outputs"] != ["".join(reference["vocabulary"][int(t)] for t in row) for row in tokens.T]:
        raise ValueError("Generation outputs disagree with reference tokens")
    actual = {}
    for layer in meta["layers"]:
        path = run / f"layer_{layer:02d}.pt"
        record = torch.load(path, map_location="cpu", weights_only=False)
        if any(p["shape"][0] != config["load"]["batch_size"] for p in record["inputs"][:3]):
            raise ValueError("Truncated Q/K/V batch")
        if any(len(outputs) != meta["repeats"] for outputs in record["stages"].values()):
            raise ValueError("Repeat count mismatch")
        actual[str(layer)] = {"sha256": digest(path), "statistics": summarize(record)}
    if actual != read(run / "summary.json"):
        raise ValueError("Summary differs from fixed operand records")
    print("FIXED_ATTENTION_CHECK_PASSED (saved evidence only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 13, 26])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=Path("/root/run/fixed-attention"))
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        check_saved(args.check)
        return
    if args.source_run is None or args.repeats < 2 or args.warmup < 0 or len(set(args.layers)) != len(args.layers):
        parser.error("source-run required; repeats>=2; warmup>=0; unique layers")
    contest.configure_runtime()
    source = args.source_run.resolve()
    old = read(source / "config.json")
    if read(source / "metadata.json")["status"] != "completed" or digest(source / "reference_capture.pt") != old["reference_sha256"]:
        raise ValueError("Invalid source reference")
    run = create_run_dir(args.output_root.resolve(), ROOT)
    shutil.copyfile(source / "reference_capture.pt", run / "reference_capture.pt")
    metadata = {"status": "running", "layers": args.layers, "source_run": str(source),
                "purpose": "untimed_selected_layer_fixed_attention", "repeats": args.repeats, "warmup": args.warmup,
                "torch": torch.__version__, "hip": torch.version.hip,
                "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                "git_status": subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"], text=True).strip()}
    originals, hook = [], None
    print(f"Fixed Attention output: {run}", flush=True)
    try:
        os.environ["PROGEN_QUANT_SCOPE"], os.environ["PROGEN_QUANT_DTYPE"] = "attn", "fp16"
        assets = Path(old["assets"])
        solution = contest.load_solution(ROOT / "quant_components", assets / "checkpoints/progen2-medium", assets / "tokenizer.json", old["device"])
        metadata["solution_metadata"] = solution.metadata
        metadata["device_name"] = torch.cuda.get_device_name(solution.device) if solution.device.type == "cuda" else str(solution.device)
        reference_metadata = read(source / "reference_metadata.json")
        for key in ("torch", "hip", "device_name"):
            if metadata[key] != reference_metadata[key]:
                raise ValueError(f"Reference environment mismatch: {key}")
        contest.validate_prefixes(solution.tokenizer, old["load"]["prefixes"], old["load"]["batch_size"], old["load"]["prefix_tokens"])
        from models.progen.modeling_progen import ProGenAttention
        modules = [(name, module) for name, module in solution.model.named_modules() if isinstance(module, ProGenAttention)]
        if any(layer < 0 or layer >= len(modules) for layer in args.layers):
            raise ValueError("Layer index outside Attention module list")
        reference = torch.load(source / "reference_capture.pt", map_location="cpu", weights_only=False)[str(old["load"]["id"])]["free"]
        step = [0]
        hook = solution.model.register_forward_pre_hook(lambda *unused: step.__setitem__(0, step[0] + 1))
        captured = set()
        records, selected = {}, {}
        for layer in args.layers:
            name, module = modules[layer]
            original = module._attn
            originals.append((module, original))
            selected[layer] = (module, original)
            def watched(query, key, value, attention_mask=None, head_mask=None, *, _module=module, _original=original, _layer=layer, _name=name):
                if step[0] != old["position"]:
                    return _original(query, key, value, attention_mask, head_mask)
                if _layer in captured or query.shape[0] != old["load"]["batch_size"]:
                    raise ValueError("Unexpected call count or truncated batch")
                print(f"Probe layer={_layer} path={_name} batch={query.shape[0]}", flush=True)
                output, record = capture_operands(_module, _original, [query, key, value, attention_mask, head_mask])
                record["module_path"] = _name
                records[_layer] = record
                captured.add(_layer)
                return output
            module._attn = watched
        generation = capture(solution, old["load"]["prefixes"], old["position"], reference["tokens"][:old["position"]])
        torch.save(generation, run / "generation_capture.pt")
        if captured != set(args.layers):
            raise ValueError("Selected layers were not all captured")
        # Replays are deferred until collection/generation has completed.
        for layer in args.layers:
            module, original = selected[layer]
            record = replay(module, original, records.pop(layer), args.repeats, args.warmup)
            torch.save(record, run / f"layer_{layer:02d}.pt")
        write_json(run / "config.json", {"source_config": old, "layers": args.layers, "module_paths": [n for n, m in modules]})
        summary = {}
        for layer in args.layers:
            path = run / f"layer_{layer:02d}.pt"
            summary[str(layer)] = {"sha256": digest(path), "statistics": summarize(torch.load(path, map_location="cpu", weights_only=False))}
        write_json(run / "summary.json", summary)
        for layer, data in summary.items():
            for stage, stats in data["statistics"].items():
                print(f"layer={layer} {stage}: " + str(stats["components"]), flush=True)
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if hook is not None:
            hook.remove()
        for module, original in originals:
            module._attn = original
        write_json(run / "metadata.json", metadata)
        set_run_permissions(run)
        print(f"Saved fixed Attention: {run}", flush=True)


if __name__ == "__main__":
    main()
