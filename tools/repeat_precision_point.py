#!/usr/bin/env python3
"""Untimed repeated shared-history/free captures around a selected Token decision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from diagnose_precision import ROOT, capture, comparison, reuse_reference, write_json
import public_test as contest
from run_storage import create_run_dir, set_run_permissions


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_name(role, repeat, mode):
    return f"{role}_{repeat:03d}_{mode}.pt"


def worker(config_path, role):
    import torch
    config = read(Path(config_path))
    run = Path(config["run"])
    load = config["load"]
    assets = Path(config["assets"])
    solution = contest.load_solution(Path(config["solutions"][role]), assets / "checkpoints/progen2-medium",
                                     assets / "tokenizer.json", config["device"])
    metadata = {"parameter_dtypes": sorted({str(p.dtype) for p in solution.model.parameters()}),
                "solution_metadata": getattr(solution, "metadata", None),
                "torch": torch.__version__, "hip": torch.version.hip, "device": config["device"],
                "device_name": torch.cuda.get_device_name(solution.device) if solution.device.type == "cuda" else str(solution.device),
                "environment": {k: v for k, v in os.environ.items() if k.startswith("PROGEN_QUANT_")}}
    write_json(run / f"{role}_metadata.json", metadata)
    if role == "control" and metadata["parameter_dtypes"] != ["torch.float32"]:
        raise ValueError("Control must have only FP32 parameters")
    reference_metadata = read(run / "reference_metadata.json")
    for key in ("torch", "hip", "device", "device_name"):
        if metadata[key] != reference_metadata[key]:
            raise ValueError(f"Reference environment mismatch: {key}")
    ref = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)[str(load["id"])]["free"]
    contest.validate_prefixes(solution.tokenizer, load["prefixes"], int(load["batch_size"]), int(load["prefix_tokens"]))
    steps = config["position"]
    for _ in range(config["warmup"]):
        if hasattr(solution, "reset"):
            solution.reset()
        contest.validate_outputs(solution.generate(load["prefixes"], steps), len(load["prefixes"]), steps)
    for repeat in range(1, config["repeats"] + 1):
        # Alternate order to expose rather than hide order-dependent behavior.
        modes = ("shared", "free") if repeat % 2 else ("free", "shared")
        for mode in modes:
            print(f"[{role}] repeat={repeat} mode={mode} tokens={steps}", flush=True)
            forced = ref["tokens"][:steps] if mode == "shared" else None
            captured = capture(solution, load["prefixes"], steps, forced)
            torch.save(captured, run / record_name(role, repeat, mode))


def build_summary(run):
    import torch
    config = read(run / "config.json")
    if digest(run / "reference_capture.pt") != config["reference_sha256"]:
        raise ValueError("Reference capture hash mismatch")
    ref = torch.load(run / "reference_capture.pt", map_location="cpu", weights_only=False)[str(config["load"]["id"])]["free"]
    position, sample = config["position"], config["sample"]
    pair = [ref["vocabulary"].index(token) for token in config["pair"]]
    if any(token not in ref["allowed_ids"] for token in pair):
        raise ValueError("Pair tokens must be in allowed_ids")
    observations = []
    for role in ("control", "candidate"):
        for repeat in range(1, config["repeats"] + 1):
            for mode in ("shared", "free"):
                path = run / record_name(role, repeat, mode)
                record = torch.load(path, map_location="cpu", weights_only=False)
                if record["vocabulary"] != ref["vocabulary"] or record["allowed_ids"] != ref["allowed_ids"]:
                    raise ValueError("Vocabulary/selection mismatch")
                logits, tokens = record["logits"], record["tokens"]
                if logits.shape != ref["logits"][:position].shape or tokens.shape != ref["tokens"][:position].shape or not torch.isfinite(logits).all():
                    raise ValueError("Invalid capture shape or values")
                picks = torch.tensor(ref["allowed_ids"])[logits[:, :, ref["allowed_ids"]].argmax(-1)]
                expected_tokens = ref["tokens"][:position] if mode == "shared" else picks
                if not torch.equal(tokens, expected_tokens):
                    raise ValueError("Captured tokens violate selection contract")
                decoded = ["".join(ref["vocabulary"][int(t)] for t in row) for row in tokens.T]
                if decoded != record["outputs"]:
                    raise ValueError("Saved outputs disagree with tokens")
                differences = picks != ref["tokens"][:position]
                firsts = []
                for column in differences.T:
                    indices = column.nonzero().flatten().tolist()
                    firsts.append(indices[0] + 1 if indices else None)
                z = logits[position - 1, sample]
                a = ref["logits"][position - 1, sample]
                history = tokens[:position - 1] == ref["tokens"][:position - 1]
                observations.append({"role": role, "repeat": repeat, "mode": mode,
                                     "capture_sha256": digest(path), "first_raw_argmax_difference_by_sample": firsts,
                                     "whole_batch_history_matches_fp32_at_point": bool(history.all()),
                                     "watched_sample_history_matches_fp32_at_point": bool(history[:, sample].all()),
                                     "pair_logits": [float(z[i]) for i in pair],
                                     "signed_pair_gap": float(z[pair[0]].double() - z[pair[1]].double()),
                                     "comparison": comparison(a, z, ref["allowed_ids"], ref["vocabulary"], 10)})
    return {"position": position, "sample_index": sample, "pair": config["pair"],
            "reference_pair_logits": [float(ref["logits"][position - 1, sample, i]) for i in pair],
            "observations": observations}


def check_saved(run):
    if read(run / "metadata.json")["status"] != "completed":
        raise ValueError("Run did not complete")
    if read(run / "summary.json") != build_summary(run):
        raise ValueError("Summary disagrees with captures")
    print("REPEAT_POINT_CHECK_PASSED (saved evidence agreement; no performance claim)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--submission", type=Path, default=ROOT / "quant_components")
    parser.add_argument("--load", default="load2_b8_l32_g256")
    parser.add_argument("--position", type=int, default=100)
    parser.add_argument("--sample", type=int, default=4)
    parser.add_argument("--pair", nargs=2, default=["E", "D"])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/precision-point-repeats")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check:
        check_saved(args.check.resolve())
        return
    contest.configure_runtime()
    if args.worker:
        worker(*args.worker)
        return
    if args.reference_run is None or args.position < 1 or args.sample < 0 or args.repeats < 1 or args.warmup < 0 or args.pair[0] == args.pair[1]:
        parser.error("Provide reference-run, positive position/repeats, nonnegative sample/warmup and two distinct pair tokens")
    source = args.reference_run.resolve()
    source_config = read(source / "config.json")
    matches = [load for load in source_config["loads"] if str(load["id"]) == args.load]
    if len(matches) != 1 or args.position > matches[0]["diagnostic_tokens"] or args.sample >= len(matches[0]["prefixes"]):
        parser.error("Point is outside selected reference load")
    run = create_run_dir(args.output_root.resolve(), ROOT)
    metadata = {"status": "running", "purpose": "untimed_point_repeats", "source_run": str(source),
                "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                "git_status": subprocess.check_output(["git", "-C", str(ROOT), "status", "--short", "--branch"], text=True).strip()}
    print(f"Point repeat output: {run}", flush=True)
    try:
        if source_config["reference"] != str(ROOT / "baseline"):
            raise ValueError("Reference was generated from a different baseline path")
        metadata["reused_reference"] = reuse_reference(source, run, source_config)
        config = {"run": str(run), "load": matches[0], "assets": source_config["assets"], "device": source_config["device"],
                  "solutions": {"control": str(ROOT / "baseline"), "candidate": str(args.submission.resolve())},
                  "position": args.position, "sample": args.sample, "pair": args.pair,
                  "repeats": args.repeats, "warmup": args.warmup, "reference_sha256": digest(run / "reference_capture.pt")}
        write_json(run / "config.json", config)
        for role in ("control", "candidate"):
            env = dict(os.environ, PROGEN_QUANT_SCOPE="none" if role == "control" else "attn", PROGEN_QUANT_DTYPE="fp16")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(run / "config.json"), role], env=env, check=True)
        summary = build_summary(run)
        write_json(run / "summary.json", summary)
        for role in ("control", "candidate"):
            for mode in ("shared", "free"):
                rows = [r for r in summary["observations"] if r["role"] == role and r["mode"] == mode]
                gaps = [r["signed_pair_gap"] for r in rows]
                print(f"{role}/{mode}: gap range [{min(gaps):.12g}, {max(gaps):.12g}], "
                      f"negative={sum(g < 0 for g in gaps)}/{len(gaps)}", flush=True)
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(run / "metadata.json", metadata)
        set_run_permissions(run)
        print(f"Saved point repeats: {run}", flush=True)


if __name__ == "__main__":
    main()
