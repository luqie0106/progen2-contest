#!/usr/bin/env python3
"""Untimed free-generation and FP32-history logits diagnostics (no benchmark changes)."""
from __future__ import annotations

import argparse
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest
from run_storage import create_run_dir, set_run_permissions


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def reuse_reference(source, run, config):
    """Use the exact saved FP32 history across candidate runs."""
    old = json.loads((source / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    refmeta = json.loads((source / "reference_metadata.json").read_text(encoding="utf-8"))
    if meta["status"] != "completed" or refmeta["parameter_dtypes"] != ["torch.float32"]:
        raise ValueError("Reuse requires a completed run with FP32 reference parameters")
    for key in ("loads", "assets", "device", "reference"):
        if old[key] != config[key]:
            raise ValueError(f"Reference reuse config mismatch: {key}")
    for name in ("reference_capture.pt", "reference_metadata.json"):
        shutil.copyfile(source / name, run / name)
    return {"source_run": str(source), "capture_sha256": hashlib.sha256((run / "reference_capture.pt").read_bytes()).hexdigest(),
            "source_metadata": meta}


def capture(solution, prefixes, steps, forced=None):
    """Observe actual model calls; shared mode changes only the selection logits."""
    import torch
    if not hasattr(solution, "model") or not hasattr(solution, "allowed_ids"):
        raise TypeError("Diagnostic requires Solution.model forward hooks and Solution.allowed_ids")
    allowed = solution.allowed_ids.detach().cpu().tolist()
    expected = [solution.tokenizer.token_to_id(c) for c in "ACDEFGHIKLMNPQRSTVWY"]
    if allowed != expected:
        raise ValueError("allowed_ids must match baseline amino-acid order (including tie breaking)")
    logits_steps = []

    def observe(module, inputs, output):
        index = len(logits_steps)
        if index >= steps:
            raise ValueError("Expected exactly one model forward per generated step")
        logits = output.logits[:, -1, :]
        if logits.ndim != 2 or logits.shape[0] != len(prefixes):
            raise ValueError("Unexpected model logits shape")
        snapshot = logits.detach().float().cpu().clone()
        if not torch.isfinite(snapshot).all():
            raise ValueError("Non-finite logits encountered")
        logits_steps.append(snapshot)
        if forced is not None:
            # Preserve the original values above. Force only the downstream greedy
            # choice; all model/KV computation still uses the implementation under test.
            replacement = output.logits.clone()
            replacement[:, -1, :] = torch.finfo(replacement.dtype).min
            ids = forced[index].to(replacement.device)
            replacement[torch.arange(len(prefixes), device=replacement.device), -1, ids] = 0
            output.logits = replacement
        return output

    if hasattr(solution, "reset"):
        solution.reset()
    hook = solution.model.register_forward_hook(observe)
    try:
        outputs = contest.validate_outputs(solution.generate(prefixes, steps), len(prefixes), steps)
    finally:
        hook.remove()
    if len(logits_steps) != steps:
        raise ValueError("Model forward count differs from generated token count; a custom adapter is required")
    logits = torch.stack(logits_steps)
    picks = torch.tensor(allowed)[logits[:, :, allowed].argmax(-1)] if forced is None else forced
    decoded = ["".join(solution.tokenizer.id_to_token(int(t)) for t in row) for row in picks.T]
    if decoded != outputs:
        raise ValueError("Observed/forced greedy tokens differ from generate(); a custom adapter is required")
    return {"logits": logits, "tokens": picks, "outputs": outputs, "allowed_ids": allowed,
            "vocabulary": [solution.tokenizer.id_to_token(i) for i in range(logits.shape[-1])]}


def worker(config_path, role):
    import torch
    config = json.loads(Path(config_path).read_text())
    run = Path(config["run"])
    assets = Path(config["assets"])
    solution = contest.load_solution(Path(config[role]), assets / "checkpoints/progen2-medium",
                                     assets / "tokenizer.json", config["device"])
    records = {}
    reference = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False) if role == "candidate" else None
    for load in config["loads"]:
        key = str(load["id"])
        steps = load["diagnostic_tokens"]
        contest.validate_prefixes(solution.tokenizer, load["prefixes"], int(load["batch_size"]), int(load["prefix_tokens"]))
        print(f"[{role}] {key}: free generation, {steps} tokens", flush=True)
        if hasattr(solution, "reset"):
            solution.reset()
        for _ in range(config.get("native_warmup", 0)):
            if hasattr(solution, "reset"):
                solution.reset()
            contest.validate_outputs(solution.generate(load["prefixes"], steps), len(load["prefixes"]), steps)
        native_runs = []
        for _ in range(config.get("native_repeats", 1)):
            if hasattr(solution, "reset"):
                solution.reset()
            native_runs.append(contest.validate_outputs(solution.generate(load["prefixes"], steps), len(load["prefixes"]), steps))
        native = native_runs[-1]
        # Persist native outputs before diagnostic hooks, even if a later stage fails.
        public = [output[:steps] for output in load["reference_outputs"]]
        native_counts = [sum(a == b for actual, expected in zip(output, public) for a, b in zip(actual, expected)) for output in native_runs]
        write_json(run / f"{role}_{key}_native.json", {"outputs_by_repeat": native_runs,
                   "public_reference_same_by_repeat": native_counts, "total_per_repeat": len(native) * steps,
                   "all_repeats_equal": all(output == native_runs[0] for output in native_runs)})
        free = capture(solution, load["prefixes"], steps)
        if role == "reference" and (free["outputs"] != native or any(output != native for output in native_runs)):
            raise ValueError("Instrumented free generation differs from uninstrumented generate()")
        shared = None
        if reference is not None:
            print(f"[{role}] {key}: shared FP32 history", flush=True)
            shared = capture(solution, load["prefixes"], steps, reference[key]["free"]["tokens"])
        records[key] = {"free": free, "shared": shared}
        write_json(run / f"{role}_{key}_observation.json", {"native_last_matches_hooked": free["outputs"] == native,
                   "note": "Candidate native/hooked mismatch may reflect instability or instrumentation; no causal attribution."})
    torch.save(records, run / f"{role}_capture.pt")
    metadata = {"solution_metadata": getattr(solution, "metadata", None), "torch": torch.__version__,
                "hip": torch.version.hip, "device": config["device"],
                "device_name": torch.cuda.get_device_name(solution.device) if solution.device.type == "cuda" else str(solution.device),
                "parameter_dtypes": sorted({str(p.dtype) for p in solution.model.parameters()})}
    if role == "reference" and metadata["parameter_dtypes"] != ["torch.float32"]:
        raise ValueError("Reference model parameters must all be FP32")
    write_json(run / f"{role}_metadata.json", metadata)


def comparison(a, b, allowed, vocabulary, k, cosine=False):
    import torch
    # Double precision on CPU for statistics, including low precision inputs.
    a, b = a.double(), b.double()
    error = (b - a).abs()
    choice = allowed[int(a[allowed].argmax())]

    def describe(z):
        scores = z[allowed]
        indices = torch.argsort(scores, descending=True, stable=True)[:k]
        values = scores[indices]
        target = z[choice]
        return {"topk": [{"token_id": allowed[i], "token": vocabulary[allowed[i]], "logit": float(v)}
                         for v, i in zip(values.tolist(), indices.tolist())],
                "margin": float(scores.topk(2).values.diff().neg()[0]),
                "argmax_token_id": allowed[int(scores.argmax())],
                "fp32_chosen_token_logit": float(target),
                "fp32_chosen_token_allowed_rank": 1 + int((scores > target).sum()),
                "fp32_chosen_token_vocab_rank": 1 + int((z > target).sum())}

    result = {"reference": describe(a), "candidate": describe(b), "fp32_chosen_token_id": choice,
              "max_absolute_error": float(error.max()), "mean_absolute_error": float(error.mean()),
              "allowed_max_absolute_error": float(error[allowed].max()),
              "allowed_mean_absolute_error": float(error[allowed].mean())}
    if cosine:
        norm = a.norm() * b.norm()
        result["cosine_similarity"] = float(a.dot(b) / norm) if norm > 0 else None
    # Union includes both choices even when a reference choice drops out of Top-K.
    ids = sorted({choice, result["candidate"]["argmax_token_id"]} |
                 {r["token_id"] for side in ("reference", "candidate") for r in result[side]["topk"]})
    result["candidate_union"] = [{"token_id": i, "token": vocabulary[i], "reference_logit": float(a[i]),
                                   "candidate_logit": float(b[i]), "delta": float(b[i] - a[i])} for i in ids]
    return result


def build_reports(reference, candidate, loads, k, cosine):
    import torch
    summaries, firsts, details = [], [], []
    for load in loads:
        key = str(load["id"])
        ref, cand = reference[key]["free"], candidate[key]["free"]
        shared = candidate[key]["shared"]
        if ref["vocabulary"] != cand["vocabulary"] or ref["vocabulary"] != shared["vocabulary"] or ref["allowed_ids"] != cand["allowed_ids"]:
            raise ValueError("Reference and candidate vocabularies must match exactly")
        if ref["logits"].shape != shared["logits"].shape or ref["tokens"].shape != cand["tokens"].shape:
            raise ValueError("Reference and candidate shapes differ")
        equal = ref["tokens"] == cand["tokens"]
        row = {"load_id": key, "same": int(equal.sum()), "total": equal.numel(),
               "consistency_rate": float(equal.double().mean()), "exact_match": bool(equal.all()),
               "public_reference_total": equal.numel(),
               "public_reference_same": sum(a == b for actual, expected in zip(ref["outputs"], load["reference_outputs"])
                                            for a, b in zip(actual, expected)),
               "first_divergence_by_sample": [],
               "first_shared_logits_difference_by_sample": [],
               "first_shared_allowed_logits_difference_by_sample": [],
               "first_shared_token_divergence_by_sample": []}
        for sample in range(equal.shape[1]):
            a = ref["logits"][:, sample]
            b = shared["logits"][:, sample]
            allowed = ref["allowed_ids"]
            shared_picks = torch.tensor(allowed)[b[:, allowed].argmax(-1)]
            for field, mask in (
                ("first_shared_logits_difference_by_sample", (a != b).any(-1)),
                ("first_shared_allowed_logits_difference_by_sample", (a[:, allowed] != b[:, allowed]).any(-1)),
                ("first_shared_token_divergence_by_sample", ref["tokens"][:, sample] != shared_picks),
            ):
                indices = mask.nonzero().flatten().tolist()
                row[field].append(indices[0] + 1 if indices else None)
            positions = (~equal[:, sample]).nonzero().flatten().tolist()
            first = positions[0] if positions else None
            row["first_divergence_by_sample"].append(None if first is None else first + 1)
            if first is not None:
                firsts.append({"load_id": key, "sample_index": sample, "generated_position": first + 1,
                               "input_position": int(load["prefix_tokens"]) + first,
                               "shared_prefix_token_ids": ref["tokens"][:first, sample].tolist(),
                               "free_generation": comparison(ref["logits"][first, sample], cand["logits"][first, sample], ref["allowed_ids"], ref["vocabulary"], k, cosine),
                               "shared_history": comparison(ref["logits"][first, sample], shared["logits"][first, sample], ref["allowed_ids"], ref["vocabulary"], k, cosine)})
        for step in range(equal.shape[0]):
            for sample in range(equal.shape[1]):
                details.append({"load_id": key, "sample_index": sample, "generated_position": step + 1,
                                **comparison(ref["logits"][step, sample], shared["logits"][step, sample], ref["allowed_ids"], ref["vocabulary"], k, cosine)})
        summaries.append(row)
    return {"loads": summaries, "all_exact": all(r["exact_match"] for r in summaries)}, firsts, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="baseline")
    parser.add_argument("--assets", default=str(ROOT / "progen2"))
    parser.add_argument("--cases", default=str(ROOT / "public_test_data/public_cases.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--load", action="append")
    parser.add_argument("--max-new-tokens", type=int, help="Default: full workload; short runs are not full consistency checks")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--reference-run", type=Path, help="Reuse FP32 capture from a trusted completed run with identical inputs/settings")
    parser.add_argument("--native-repeats", type=int, default=1, help="Untimed native repeats in the same model process before hooks")
    parser.add_argument("--native-warmup", type=int, default=0, help="Untimed native warmups before repeat observations")
    parser.add_argument("--output-root", default=str(ROOT / "data/precision-diagnostics"))
    parser.add_argument("--worker", nargs=2, metavar=("CONFIG", "ROLE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    contest.configure_runtime()
    if args.worker:
        worker(*args.worker)
        return
    if args.top_k < 2 or args.top_k > 20 or (args.max_new_tokens is not None and args.max_new_tokens < 1):
        parser.error("top-k must be 2..20 and max-new-tokens must be positive")
    if args.native_repeats < 1 or args.native_warmup < 0:
        parser.error("native-repeats must be positive; native-warmup must be nonnegative")
    loads = json.loads(Path(args.cases).read_text())["loads"]
    unknown = set(args.load or []) - {str(load["id"]) for load in loads}
    if unknown:
        parser.error(f"Unknown load IDs: {sorted(unknown)}")
    loads = [dict(load, diagnostic_tokens=min(args.max_new_tokens or int(load["new_tokens"]), int(load["new_tokens"])))
             for load in loads if not args.load or str(load["id"]) in args.load]
    run = create_run_dir(Path(args.output_root).expanduser().resolve(), ROOT)
    config = {"run": str(run), "reference": str(ROOT / "baseline"),
              "candidate": str(Path(args.submission).expanduser().resolve()), "assets": str(Path(args.assets).expanduser().resolve()),
              "device": args.device, "loads": loads,
              "native_repeats": args.native_repeats, "native_warmup": args.native_warmup}
    write_json(run / "config.json", config)
    metadata = {"status": "running", "purpose": "untimed_precision_diagnostic", "top_k": args.top_k, "cosine": args.cosine,
                "environment": {k: v for k, v in os.environ.items() if k.startswith(("PROGEN_", "QUANT_")) or k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")},
                "positions": "generated_position is 1-based; sample_index/input_position are 0-based",
                "rank": "competition rank: 1 + count(strictly greater); argmax ties use allowed_ids order",
                "statistics": "full vocabulary; selection and top-k restricted to 20 amino acids",
                "full_workloads": all(l["diagnostic_tokens"] == int(l["new_tokens"]) for l in loads),
                "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                "git_status": subprocess.check_output(["git", "-C", str(ROOT), "status", "--short", "--branch"], text=True).strip()}
    print(f"Precision diagnostic output: {run}", flush=True)
    try:
        roles = ("reference", "candidate")
        if args.reference_run:
            metadata["reused_reference"] = reuse_reference(args.reference_run.expanduser().resolve(), run, config)
            roles = ("candidate",)
        for role in roles:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(run / "config.json"), role], check=True)
        if args.reference_run:
            reference_metadata = json.loads((run / "reference_metadata.json").read_text(encoding="utf-8"))
            candidate_metadata = json.loads((run / "candidate_metadata.json").read_text(encoding="utf-8"))
            for key in ("torch", "hip", "device", "device_name"):
                if reference_metadata[key] != candidate_metadata[key]:
                    raise ValueError(f"Reused reference environment differs: {key}")
        import torch
        ref = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)
        cand = torch.load(run / "candidate_capture.pt", map_location="cpu", weights_only=False)
        summary, first, details = build_reports(ref, cand, loads, args.top_k, args.cosine)
        write_json(run / "summary.json", summary)
        write_json(run / "first_divergence.json", first)
        write_json(run / "topk_comparison.json", details)
        metadata["status"] = "completed"
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(run / "metadata.json", metadata)
        set_run_permissions(run)
        print(f"Saved diagnostic: {run}", flush=True)


if __name__ == "__main__":
    main()
