#!/usr/bin/env python3
"""Untimed cross-generation full-B8 layer boundary comparison at a fixed Token step."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from diagnose_precision import ROOT, capture, write_json
import public_test as contest
from probe_fixed_attention import pack
from repeat_precision_point import digest, read
from run_storage import create_run_dir, set_run_permissions


def trace_once(solution, reference, load, position):
    step, fields, state = [0], {}, {}
    hooks, originals = [], []
    module_paths = {id(module): name for name, module in solution.model.named_modules()}
    def save(name, value):
        if step[0] == position:
            if name in fields:
                raise ValueError(f"Duplicate boundary: {name}")
            fields[name] = pack(value)
    try:
        hooks.append(solution.model.register_forward_pre_hook(lambda *unused: step.__setitem__(0, step[0]+1)))
        for index, block in enumerate(solution.model.transformer.h):
            prefix = f"layer_{index:02d}"
            hooks.append(block.register_forward_pre_hook(lambda m, x, n=prefix: save(n+"/input", x[0])))
            for label, module in (("normalized", block.ln_1), ("qkv_projection", block.attn.qkv_proj), ("projected_attention", block.attn.out_proj), ("mlp_output", block.mlp)):
                hooks.append(module.register_forward_hook(lambda m, x, y, n=prefix+"/"+label: save(n, y)))
            hooks.append(block.register_forward_hook(lambda m, x, y, n=prefix: save(n+"/output", y[0])))
            module, original = block.attn, block.attn._attn
            originals.append((module, original))
            def watched(q, k, v, attention_mask=None, head_mask=None, *, n=prefix, m=module, fn=original):
                for name, value in (("query", q), ("key", k), ("value", v), ("attention_mask", attention_mask), ("head_mask", head_mask)):
                    save(n+"/"+name, value)
                if step[0] == position:
                    divisor = inspect.signature(fn).parameters.get("_divisor")
                    state[n] = {"module_path": module_paths[id(m)], "scale_attn": float(m.scale_attn),
                                "effective_divisor": float(m.scale_attn) if divisor is None else float(divisor.default),
                                "operand_dtype": str(getattr(m, "_quant_dtype", torch.float32)),
                                "causal_mask": pack(m.bias[:, :, k.shape[-2]-q.shape[-2]:k.shape[-2], :k.shape[-2]]),
                                "masked_bias": pack(m.masked_bias)}
                result = fn(q, k, v, attention_mask, head_mask)
                save(n+"/attention_output", result[0])
                return result
            module._attn = watched
        hooks.append(solution.model.transformer.ln_f.register_forward_hook(lambda m, x, y: save("final_norm", y)))
        hooks.append(solution.model.lm_head.register_forward_hook(lambda m, x, y: save("lm_head", y)))
        generation = capture(solution, load["prefixes"], position, reference["tokens"][:position])
        if len(state) != len(solution.model.transformer.h):
            raise ValueError("Not all layer boundaries were captured")
        order = ("input", "normalized", "qkv_projection", "query", "key", "value", "attention_mask", "head_mask",
                 "attention_output", "projected_attention", "mlp_output", "output")
        expected = [f"layer_{i:02d}/{name}" for i in range(len(solution.model.transformer.h)) for name in order] + ["final_norm", "lm_head"]
        if list(fields) != expected:
            raise ValueError("Unexpected boundary order or missing hook observations")
        return {"fields": fields, "attention_state": state, "generation": generation}
    finally:
        for hook in hooks:
            hook.remove()
        for module, original in originals:
            module._attn = original


def compare_fields(first, current):
    if list(first) != list(current):
        raise ValueError("Boundary order/coverage changed")
    rows = []
    for name, a in first.items():
        b = current[name]
        if a is None or b is None:
            rows.append({"boundary": name, "layout_changed": a != b, "different_values": a != b,
                         "different_elements": None, "max_absolute_difference": None})
            continue
        layout = any(a[key] != b[key] for key in ("shape", "stride", "storage_offset", "dtype"))
        if a["shape"] != b["shape"]:
            raise ValueError(f"Shape changed: {name}")
        x, y = a["values"], b["values"]
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(f"Nonfinite boundary: {name}")
        difference = y.double()-x.double()
        rows.append({"boundary": name, "layout_changed": layout, "different_values": bool((x != y).any()),
                     "different_elements": int((x != y).sum()), "max_absolute_difference": float(difference.abs().max())})
    return rows


def build_summary(run):
    config = read(run / "config.json")
    old = config["source_config"]
    if digest(run / "reference_capture.pt") != old["reference_sha256"]:
        raise ValueError("Reference hash mismatch")
    reference = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)[str(old["load"]["id"])]["free"]
    output = []
    for role in ("control", "candidate"):
        first = torch.load(run / f"{role}_001.pt", map_location="cpu", weights_only=False)
        for repeat in range(1, config["repeats"]+1):
            path = run / f"{role}_{repeat:03d}.pt"
            current = first if repeat == 1 else torch.load(path, map_location="cpu", weights_only=False)
            generated = current["generation"]
            if not torch.equal(generated["tokens"], reference["tokens"][:old["position"]]):
                raise ValueError("Token history differs from reference")
            if generated["outputs"] != ["".join(reference["vocabulary"][int(t)] for t in row) for row in generated["tokens"].T]:
                raise ValueError("Outputs disagree with saved tokens")
            expected = config["load_layers"][role]
            if list(current["fields"]) != expected or len(current["attention_state"]) != config["layer_counts"][role]:
                raise ValueError("Boundary coverage mismatch")
            for name, value in current["fields"].items():
                if value is not None and not name.endswith(("attention_mask", "head_mask")) and value["shape"][0] != old["load"]["batch_size"]:
                    raise ValueError("Truncated batch")
            comparisons = compare_fields(first["fields"], current["fields"])
            differences = [r["boundary"] for r in comparisons if r["different_values"] or r["layout_changed"]]
            state_changes = []
            for name, a in first["attention_state"].items():
                b = current["attention_state"][name]
                for key in ("module_path", "scale_attn", "effective_divisor", "operand_dtype"):
                    if a[key] != b[key]:
                        state_changes.append(name+"/"+key)
                for row in compare_fields({key: a[key] for key in ("causal_mask", "masked_bias")},
                                          {key: b[key] for key in ("causal_mask", "masked_bias")}):
                    if row["different_values"] or row["layout_changed"]:
                        state_changes.append(name+"/"+row["boundary"])
            z = generated["logits"][old["position"]-1, old["sample"]]
            pair = [generated["vocabulary"].index(t) for t in old["pair"]]
            pick = generated["allowed_ids"][int(z[generated["allowed_ids"]].argmax())]
            output.append({"role": role, "repeat": repeat, "sha256": digest(path),
                           "first_changed_boundary": differences[0] if differences else None,
                           "attention_state_changes": state_changes,
                           "signed_pair_gap": float(z[pair[0]].double()-z[pair[1]].double()),
                           "winner": generated["vocabulary"][pick], "comparisons": comparisons})
    return output


def worker(run, role):
    config = read(run / "config.json")
    old = config["source_config"]
    assets = Path(old["assets"])
    solution = contest.load_solution(ROOT / ("baseline" if role == "control" else "quant_components"),
                                     assets / "checkpoints/progen2-medium", assets / "tokenizer.json", old["device"])
    metadata = {"torch": torch.__version__, "hip": torch.version.hip,
                "device_name": torch.cuda.get_device_name(solution.device) if solution.device.type == "cuda" else str(solution.device),
                "solution_metadata": solution.metadata,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "fp16_reduced_precision_reduction": getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
                "environment": {k: v for k, v in os.environ.items() if k.startswith("PROGEN_QUANT_") or k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                "parameter_dtypes": sorted({str(p.dtype) for p in solution.model.parameters()})}
    if role == "control" and metadata["parameter_dtypes"] != ["torch.float32"]:
        raise ValueError("Control must have FP32 parameters")
    for key in ("torch", "hip", "device_name"):
        if metadata[key] != read(run / "reference_metadata.json")[key]:
            raise ValueError(f"Reference environment mismatch: {key}")
    write_json(run / f"{role}_metadata.json", metadata)
    reference = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)[str(old["load"]["id"])]["free"]
    contest.validate_prefixes(solution.tokenizer, old["load"]["prefixes"], old["load"]["batch_size"], old["load"]["prefix_tokens"])
    for _ in range(config["warmup"]):
        if hasattr(solution, "reset"):
            solution.reset()
        contest.validate_outputs(solution.generate(old["load"]["prefixes"], old["position"]), old["load"]["batch_size"], old["position"])
    for repeat in range(1, config["repeats"]+1):
        print(f"{role}: whole-model shared-history trace {repeat}/{config['repeats']}", flush=True)
        record = trace_once(solution, reference, old["load"], old["position"])
        torch.save(record, run / f"{role}_{repeat:03d}.pt")
        if repeat == 1:
            write_json(run / f"{role}_coverage.json", {"fields": list(record["fields"]), "layers": len(record["attention_state"])})
        del record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=Path("/root/run/precision-boundaries"))
    parser.add_argument("--check", type=Path)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check:
        if read(args.check / "metadata.json")["status"] != "completed" or read(args.check / "summary.json") != build_summary(args.check):
            raise ValueError("Incomplete run or saved summary mismatch")
        print("BOUNDARY_TRACE_CHECK_PASSED (saved evidence only)")
        return
    contest.configure_runtime()
    if args.worker:
        worker(Path(args.worker[0]), args.worker[1])
        return
    if args.source_run is None or args.repeats < 2 or args.warmup < 0:
        parser.error("Provide source-run; repeats>=2, warmup>=0")
    source = args.source_run.resolve()
    old = read(source / "config.json")
    if read(source / "metadata.json")["status"] != "completed" or digest(source / "reference_capture.pt") != old["reference_sha256"]:
        raise ValueError("Invalid source reference")
    run = create_run_dir(args.output_root.resolve(), ROOT)
    for name in ("reference_capture.pt", "reference_metadata.json"):
        shutil.copyfile(source / name, run / name)
    config = {"source_config": old, "repeats": args.repeats, "warmup": args.warmup}
    write_json(run / "config.json", config)
    metadata = {"status": "running", "purpose": "untimed_cross_generation_boundary_trace", "source_run": str(source),
                "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                "git_status": subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"], text=True).strip()}
    print(f"Boundary trace output: {run}", flush=True)
    try:
        for role in ("control", "candidate"):
            env = dict(os.environ, PROGEN_QUANT_SCOPE="none" if role == "control" else "attn", PROGEN_QUANT_DTYPE="fp16")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(run), role], env=env, check=True)
        config["load_layers"], config["layer_counts"] = {}, {}
        for role in ("control", "candidate"):
            coverage = read(run / f"{role}_coverage.json")
            config["load_layers"][role], config["layer_counts"][role] = coverage["fields"], coverage["layers"]
        write_json(run / "config.json", config)
        summary = build_summary(run)
        write_json(run / "summary.json", summary)
        for row in summary:
            print(f"{row['role']} repeat={row['repeat']} first_changed={row['first_changed_boundary']} "
                  f"gap={row['signed_pair_gap']:.12g} winner={row['winner']}", flush=True)
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(run / "metadata.json", metadata)
        set_run_permissions(run)
        print(f"Saved boundary traces: {run}", flush=True)


if __name__ == "__main__":
    main()
