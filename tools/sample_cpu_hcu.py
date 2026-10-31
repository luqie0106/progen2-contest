#!/usr/bin/env python3
"""Independent controls, Python CPU stack samples and explicit-phase HIP timeline."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

from run_storage import create_run_dir, set_run_permissions
from timeline_report import analyze

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def source_state():
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout
    return dict(commit=git("rev-parse", "HEAD").decode().strip(),
                branch=git("branch", "--show-current").decode().strip(),
                diff_sha256=hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest())


class ForwardPhases:
    def __init__(self, model, record_function=None, track_cpu=False):
        self.step = 0
        self.phase = "outside_forward"
        self.active = None
        self.record_function = record_function
        self.track_cpu = track_cpu
        self.cpu_times = {}
        self.handles = [model.register_forward_pre_hook(self.before),
                        model.register_forward_hook(self.after, always_call=True, prepend=True)]

    def before(self, _module, _inputs):
        self.phase = "prefill" if self.step == 0 else "decode"
        name = "timeline.forward.prefill" if self.step == 0 else f"timeline.forward.decode.{self.step:04d}"
        self.step += 1
        if self.track_cpu:
            self.clock = time.perf_counter(), time.thread_time()
        if self.record_function:
            self.active = self.record_function(name)
            self.active.__enter__()

    def after(self, _module, _inputs, _outputs):
        if self.track_cpu and self.phase != "outside_forward":
            values = self.cpu_times.setdefault(self.phase, dict(wall_s=0., main_thread_cpu_s=0., forwards=0))
            values["wall_s"] += time.perf_counter() - self.clock[0]
            values["main_thread_cpu_s"] += time.thread_time() - self.clock[1]
            values["forwards"] += 1
        if self.active:
            self.active.__exit__(None, None, None)
            self.active = None
        self.phase = "outside_forward"

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.after(None, None, None)


class PythonSamples:
    """GIL-dependent Python stack snapshots; not native/perf CPU sampling."""
    def __init__(self, phases, interval_s=.005):
        self.phases, self.interval_s = phases, interval_s
        self.target = threading.get_ident()
        self.stop = threading.Event()
        self.counts = Counter()
        self.times = []
        self.worker = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.wait(self.interval_s):
            frame = sys._current_frames().get(self.target)
            stack = []
            while frame and len(stack) < 64:
                stack.append(f"{frame.f_code.co_filename}:{frame.f_lineno}:{frame.f_code.co_name}")
                frame = frame.f_back
            self.times.append(time.perf_counter())
            self.counts[self.phases.phase, tuple(reversed(stack))] += 1

    def start(self):
        self.started = time.perf_counter()
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self.worker.start()

    def finish(self):
        self.stop.set()
        self.worker.join()
        elapsed = time.perf_counter() - self.started
        return dict(interval_s=self.interval_s, started_utc=self.started_utc,
                    elapsed_s=elapsed, sample_count=sum(self.counts.values()),
                    sample_times_s=[t - self.started for t in self.times],
                    expected_intervals=elapsed / self.interval_s,
                    stacks=[dict(phase=phase, stack=list(stack), samples=count)
                            for (phase, stack), count in self.counts.most_common()],
                    limitation="Python sampler needs the GIL; native stacks and time held by native code are not resolved. "
                    "Counts are not CPU-time percentages; scheduler/GIL delays bias sampling.")


def timed_generate(solution, prefixes, tokens, torch, device):
    solution.reset()
    torch.cuda.synchronize(device)
    wall, process, thread = time.perf_counter(), time.process_time(), time.thread_time()
    outputs = solution.generate(prefixes, tokens)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - wall
    process = time.process_time() - process
    thread = time.thread_time() - thread
    return outputs, dict(wall_s=elapsed, process_cpu_s=process, main_thread_cpu_s=thread,
                         process_cpu_per_wall=process / elapsed,
                         main_thread_cpu_per_wall=thread / elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", choices=("baseline", "rope_sdpa"), required=True)
    parser.add_argument("--load", default="load1_b1_l32_g256")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--output-root", default=str(ROOT / "data/cpu-hcu"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--with-stack", action="store_true", help="Also request ATen source stacks from the vendor profiler")
    parser.add_argument("--modules", action="store_true", help="Extra module hooks; adds overhead, use matched settings")
    args = parser.parse_args()
    import public_test as contest
    contest.configure_runtime()
    import torch
    from profile_inference import ModuleScopes, write_events, write_device_events
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("CPU/HCU capture requires the real HIP/DCU environment")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("Use the DCU cuda interface")
    torch.cuda.set_device(device)
    loads = json.loads((ROOT / "public_test_data/public_cases.json").read_text())["loads"]
    load = next((item for item in loads if item["id"] == args.load), None)
    if load is None or not 2 <= args.tokens <= load["new_tokens"]:
        parser.error("Require a valid load and 2 <= tokens <= its full generation length")
    run = create_run_dir(Path(args.output_root).expanduser().resolve(), ROOT)
    metadata = dict(status="running", purpose="cpu_hcu_short_diagnostic_not_benchmark", options=vars(args),
                    source=source_state(), batch_size=load["batch_size"], profile_tokens=args.tokens,
                    torch=torch.__version__, hip=torch.version.hip, device_name=torch.cuda.get_device_name(device),
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    controls=[], phase_times_s={}, cpu_threads=torch.get_num_threads(),
                    cpu_interop_threads=torch.get_num_interop_threads(), logical_cpu_count=os.cpu_count(),
                    thread_environment={k: os.environ.get(k) for k in
                                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                    runtime_environment={k: os.environ.get(k) for k in
                        ("HIP_LAUNCH_BLOCKING", "CUDA_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY",
                         "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "PROGEN_ATTENTION_BACKEND", "PROGEN_QKV_LAYOUT")},
                    cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    external_samplers={name: shutil.which(name) for name in ("py-spy", "perf", "hy-smi")},
                    limitations=["No hardware compute-utilization or memory-bandwidth counter collected.",
                                 "Short-window CPU controls are diagnostics, not full Benchmark timings."])

    def save():
        (run / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @contextmanager
    def stage(name):
        metadata["current_stage"] = name
        metadata["stage_started_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        print(f"BEGIN {name}", flush=True)
        begun = time.perf_counter()
        try:
            yield
        finally:
            metadata["phase_times_s"][name] = time.perf_counter() - begun
            save()
            print(f"END {name}: {metadata['phase_times_s'][name]:.3f}s", flush=True)

    def validate(outputs):
        contest.validate_outputs(outputs, load["batch_size"], args.tokens)
        same = sum(a == b for actual, reference in zip(outputs, load["reference_outputs"])
                   for a, b in zip(actual, reference[:args.tokens]))
        expected = load["batch_size"] * args.tokens
        if same != expected:
            raise RuntimeError(f"Output mismatch {same}/{expected}")
        return dict(same=same, total=expected)

    print(f"CPU/HCU output: {run}", flush=True)
    save()
    try:
        assets = ROOT / "progen2"
        with stage("model_load"):
            solution = contest.load_solution(ROOT / args.submission, assets / "checkpoints/progen2-medium",
                                             assets / "tokenizer.json", args.device)
            metadata["solution_metadata"] = solution.metadata
        with stage("warmup"):
            solution.generate(load["warmup_prefixes"], args.tokens)
            torch.cuda.synchronize(device)
        with stage("unprofiled_controls"):
            for _ in range(3):
                outputs, values = timed_generate(solution, load["prefixes"], args.tokens, torch, device)
                values.update(validate(outputs))
                metadata["controls"].append(values)
        with stage("python_stack_sample"):
            phases = ForwardPhases(solution.model, track_cpu=True)
            sampler = PythonSamples(phases)
            sampler.start()
            try:
                outputs, values = timed_generate(solution, load["prefixes"], args.tokens, torch, device)
            finally:
                sampled = sampler.finish()
                phases.close()
            metadata["sampled_control"] = dict(values, **validate(outputs))
            metadata["sampled_phase_cpu_times"] = phases.cpu_times
            (run / "python-stacks.json").write_text(json.dumps(sampled, indent=2), encoding="utf-8")
        solution.reset()
        torch.cuda.synchronize(device)
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA],
                                      with_stack=args.with_stack)
        scopes = None
        phases = None
        with stage("profiler_start"):
            prof.start()
        try:
            if args.modules:
                scopes = ModuleScopes(solution.model, torch, torch.profiler.record_function)
            phases = ForwardPhases(solution.model, torch.profiler.record_function)
            with stage("profile_generate"):
                with torch.profiler.record_function("timeline.generate"):
                    outputs = solution.generate(load["prefixes"], args.tokens)
                    torch.cuda.synchronize(device)
            if phases.step != args.tokens:
                raise RuntimeError("Model forward count differs from generated steps")
        finally:
            if phases:
                phases.close()
            if scopes:
                scopes.close()
            with stage("profiler_stop_and_collect"):
                prof.stop()
        metadata["profile_consistency"] = validate(outputs)
        with stage("export_trace_and_csv"):
            prof.export_chrome_trace(str(run / "timeline.trace.json"))
            native = prof.events()
            labels = {"timeline.generate", "timeline.forward.prefill"}
            labels.update(f"timeline.forward.decode.{i:04d}" for i in range(1, args.tokens))
            if scopes:
                labels.update(scopes.labels)
            averages = [e for e in prof.key_averages() if not (
                str(e.device_type).split(".")[-1].upper() in {"CUDA", "HIP"} and e.key in labels)]
            write_events(run / "operators.csv", averages)
            metadata["device_capture"] = write_device_events(run / "device.csv", native, labels)
            metadata["aten_source_stack_event_count"] = sum(bool(getattr(e, "stack", None)) for e in native)
        with stage("offline_timeline_analysis"):
            report = analyze(json.loads((run / "timeline.trace.json").read_text()), load["batch_size"], args.tokens)
            (run / "timeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            from cpu_token_budget import process_run
            process_run(run, metadata)
        if source_state() != metadata["source"]:
            raise RuntimeError("Source changed during capture; discard matched comparison")
        metadata["status"] = "completed"
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        save()
        set_run_permissions(run)
        print(f"CPU/HCU output: {run}", flush=True)


if __name__ == "__main__":
    main()
