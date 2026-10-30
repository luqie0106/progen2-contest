#!/usr/bin/env python3
"""Independent native py-spy capture with explicit generation/forward markers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

from run_storage import create_run_dir, set_run_permissions
from sample_cpu_hcu import ROOT, source_state
from report_pyspy import check_pair, profile_summary, native_smoke_supported


def sampling_source_state():
    # git diff omits untracked files, including these tools before first commit.
    state = source_state()
    digest = hashlib.sha256()
    for name in ("sample_pyspy.py", "report_pyspy.py"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    return dict(state, pyspy_tools_sha256=digest.hexdigest())


def pyspy_native_smoke_window(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        hashlib.pbkdf2_hmac("sha256", b"profiling-test", b"salt", 200000)


def pyspy_prefill_forward(original, args, kwargs):
    return original(*args, **kwargs)


def pyspy_decode_forward(original, args, kwargs):
    return original(*args, **kwargs)


def pyspy_generation_window(solution, prefixes, tokens, torch):
    output = solution.generate(prefixes, tokens)
    torch.cuda.synchronize()
    return output


def record_command(binary, output, worker, rate):
    # Include idle stacks to observe waiting; never --gil, which drops active
    # native extension work after releasing the GIL. No --duration: loading is
    # outside the worker's generation deadline and filtered by marker frames.
    return [binary, "record", "--native", "--idle", "--rate", str(rate),
            "--format", "speedscope", "--output", str(output), "--", *worker]


def run_logged(command, log):
    environment = os.environ.copy()
    environment.setdefault("RUST_BACKTRACE", "1")
    with subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True, env=environment) as process:
        try:
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            # Only our isolated command group, including any orphaned target.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def worker(args, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        pyspy_native_smoke_window(2)
        return
    import public_test as contest
    contest.configure_runtime()
    import torch
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("Model sampling requires the real HIP/DCU environment")
    torch.cuda.set_device(0)
    loads = json.loads((ROOT / "public_test_data/public_cases.json").read_text())["loads"]
    load = next((value for value in loads if value["id"] == args.load), None)
    if load is None or not 2 <= args.tokens <= load["new_tokens"]:
        raise ValueError("Invalid load or short-window token count")
    result = dict(status="running", mode=args.mode, source=sampling_source_state(), submission=args.submission,
                  load=args.load, tokens=args.tokens, batch_size=load["batch_size"], runs=[],
                  torch=torch.__version__, hip=torch.version.hip, device_name=torch.cuda.get_device_name(0),
                  cpu_threads=torch.get_num_threads(), backend=os.environ.get("PROGEN_ATTENTION_BACKEND", "sdpa-auto"),
                  layout=os.environ.get("PROGEN_QKV_LAYOUT", "native"),
                  cpu_interop_threads=torch.get_num_interop_threads(),
                  float32_matmul_precision=torch.get_float32_matmul_precision(),
                  matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  runtime_environment={key: os.environ.get(key) for key in
                      ("HIP_LAUNCH_BLOCKING", "CUDA_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY",
                       "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                  process_id=os.getpid(), main_thread_native_id=threading.get_native_id(),
                  started_utc=datetime.now(timezone.utc).isoformat())

    def save():
        (directory / "worker.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    save()
    original = None
    try:
        assets = ROOT / "progen2"
        solution = contest.load_solution(ROOT / args.submission, assets / "checkpoints/progen2-medium",
                                         assets / "tokenizer.json", "cuda:0")
        result["solution_metadata"] = solution.metadata
        # Match warmup between independent control/native processes.
        for _ in range(3):
            solution.reset()
            solution.generate(load["warmup_prefixes"], args.tokens)
        torch.cuda.synchronize()
        original = solution.model.forward
        state = dict(step=0)

        def dispatch(*values, **kwargs):
            marker = pyspy_prefill_forward if state["step"] == 0 else pyspy_decode_forward
            state["step"] += 1
            return marker(original, values, kwargs)

        # Identical two-function markers in control and native-sampled runs.
        solution.model.forward = dispatch
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            solution.reset()
            torch.cuda.synchronize()
            state["step"] = 0
            begun, cpu, process = time.perf_counter(), time.thread_time(), time.process_time()
            outputs = pyspy_generation_window(solution, load["prefixes"], args.tokens, torch)
            elapsed = time.perf_counter() - begun
            cpu = time.thread_time() - cpu
            process = time.process_time() - process
            contest.validate_outputs(outputs, load["batch_size"], args.tokens)
            same = sum(a == b for actual, expected in zip(outputs, load["reference_outputs"])
                       for a, b in zip(actual, expected[:args.tokens]))
            total = load["batch_size"] * args.tokens
            if same != total or state["step"] != args.tokens:
                raise RuntimeError("Output/forward-count mismatch")
            result["runs"].append(dict(wall_s=elapsed, main_thread_cpu_s=cpu, process_cpu_s=process,
                                       same=same, total=total))
            save()
        if sampling_source_state() != result["source"]:
            raise RuntimeError("Source changed during native sampling")
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        if original is not None:
            solution.model.forward = original
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", choices=("both", "baseline", "rope_sdpa"), default="both")
    parser.add_argument("--load", default="load1_b1_l32_g256")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=10, help="Generation-loop duration per worker, excluding startup")
    parser.add_argument("--rate", type=int, default=100)
    parser.add_argument("--py-spy", default="py-spy")
    parser.add_argument("--output-root", default=str(ROOT / "data/pyspy"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("control", "native"), default="control", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seconds < 2 or not 1 <= args.rate <= 1000:
        parser.error("Require seconds >= 2 and rate between 1 and 1000")
    if args.worker:
        if not args.smoke and args.submission == "both":
            parser.error("Worker needs one submission")
        worker(args, Path(args.output_root))
        return
    binary = shutil.which(args.py_spy)
    if not binary:
        parser.error("py-spy executable not found")
    root = create_run_dir(Path(args.output_root).expanduser().resolve(), ROOT)
    variants = ["baseline", "rope_sdpa"] if args.submission == "both" else [args.submission]
    manifest = dict(status="running", source=sampling_source_state(), variants=variants, commands=[], options=vars(args),
                    pyspy_version=subprocess.run([binary, "--version"], check=True, capture_output=True, text=True).stdout.strip(),
                    purpose="native_cpu_stack_diagnostic_not_benchmark")

    def save():
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def execute(label, command):
        manifest["commands"].append(dict(label=label, command=command, status="running"))
        save()
        print(f"BEGIN {label}", flush=True)
        with (root / f"{label}.log").open("w") as log:
            run_logged(command, log)
        manifest["commands"][-1]["status"] = "completed"
        save()
        print(f"END {label}", flush=True)

    print(f"Native CPU output: {root}", flush=True)
    save()
    try:
        smoke = root / "smoke"
        smoke.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--smoke", "--output-root", str(smoke)]
        execute("native-smoke", record_command(binary, smoke / "native.speedscope.json", command, args.rate))
        if not native_smoke_supported(json.loads((smoke / "native.speedscope.json").read_text())):
            raise RuntimeError("Native crypto frames not resolved in smoke test; inspect raw profile/log, no fallback")
        for variant in variants:
            for mode in ("control", "native"):
                folder = root / variant / mode
                folder.mkdir(parents=True)
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--mode", mode,
                           "--submission", variant, "--load", args.load, "--tokens", str(args.tokens),
                           "--seconds", str(args.seconds), "--output-root", str(folder)]
                if mode == "native":
                    command = record_command(binary, folder / "native.speedscope.json", command, args.rate)
                execute(f"{variant}-{mode}", command)
                completed = json.loads((folder / "worker.json").read_text())
                if completed["status"] != "completed" or completed["source"] != manifest["source"]:
                    raise RuntimeError(f"Worker failed or changed source: {variant}/{mode}")
                if mode == "native":
                    summary, _ = profile_summary(json.loads((folder / "native.speedscope.json").read_text()))
                    if not summary["generation_stack_samples"]:
                        raise RuntimeError(f"No generation stacks in {variant} capture")
        if sampling_source_state() != manifest["source"]:
            raise RuntimeError("Source changed during paired capture")
        manifest["status"] = "completed"
        save()
        report = check_pair(root)
        for row in report["variants"]:
            print(f"{row['variant']}: overhead={row['sampled_to_control_ratio']:.3f}x, "
                  f"generation samples={row['stack_summary']['generation_stack_samples']}, "
                  f"native={row['native_profile_status']}", flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        if manifest["commands"] and manifest["commands"][-1]["status"] == "running":
            manifest["commands"][-1]["status"] = "failed"
        raise
    finally:
        save()
        set_run_permissions(root)
        print(f"Native CPU output: {root}", flush=True)


if __name__ == "__main__":
    main()
