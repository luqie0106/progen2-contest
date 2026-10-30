"""Inspect py-spy sampled stacks; presence counts are not four-way CPU time."""
from collections import Counter
import json
from pathlib import Path
import statistics


def profile_summary(document, marker="pyspy_generation_window"):
    frames = document["shared"]["frames"]
    selected_profiles = []
    phases, leaves, hints = Counter(), Counter(), Counter()
    total, selected, native_samples = 0, 0, 0
    for profile in document["profiles"]:
        if profile["type"] != "sampled":
            raise ValueError("Expected sampled speedscope data")
        samples = profile["samples"]
        weights = profile.get("weights", [1] * len(samples))
        if len(samples) != len(weights):
            raise ValueError("Sample/weight lengths differ")
        kept, kept_weights = [], []
        for sample, weight in zip(samples, weights):
            total += 1
            stack = [frames[index] for index in sample]
            if not any(frame["name"] == marker for frame in stack):
                continue
            selected += 1
            kept.append(sample)
            kept_weights.append(weight)
            names = [frame["name"] for frame in stack]
            phase = ("prefill" if "pyspy_prefill_forward" in names else
                     "decode" if "pyspy_decode_forward" in names else "generation_other")
            phases[phase] += 1
            leaf = stack[-1] if stack else {}
            leaves[(phase, leaf.get("name", ""), leaf.get("file", ""))] += 1
            native = [frame for frame in stack if is_native_frame(frame)]
            native_samples += bool(native)
            text = "\n".join(frame["name"] + " " + (frame.get("file") or "") for frame in native).lower()
            families = {
                "hip_hsa_context": ("hiplaunch", "hipext", "hipstream", "hipdevice", "libamdhip", "libhsa", "hsa_", "rocr"),
                "dispatcher_or_operator_entry_context": ("c10::dispatcher", "at::_ops", "operatorentry", "redispatch"),
                "aten_native_context": ("at::native", "tensoriterator", "libtorch_cpu", "libtorch_hip"),
                "wait_or_sync_symbol_context": ("synchronize", "signal_wait", "futex", "pthread_cond_wait", "nanosleep"),
            }
            for family, patterns in families.items():
                if any(pattern in text for pattern in patterns):
                    hints[family] += 1
        if kept:
            selected_profiles.append(dict(profile, samples=kept, weights=kept_weights,
                                          startValue=0, endValue=sum(kept_weights),
                                          name=profile["name"] + " (generation only)"))
    filtered = dict(document, profiles=selected_profiles, activeProfileIndex=0)
    return dict(all_thread_samples=total, generation_stack_samples=selected,
                generation_samples_with_native_frame=native_samples,
                phase_sample_counts=dict(phases), nonexclusive_native_stack_presence_hints=dict(hints),
                top_leaf_frames=[dict(phase=p, name=n, file=f, samples=count)
                                 for (p, n, f), count in leaves.most_common(40)],
                limitations=["Sample presence is not exact consumed CPU time or time per generated token.",
                    "Native family hints overlap; do not sum them or label all ATen native code Dispatcher.",
                    "Idle threads are included by capture policy; wait symbols do not separate busy-spin from blocked time.",
                    "Only stacks containing the explicit generation marker are retained; loading/warmup/validation are excluded.",
                    "py-spy sees Python threads and their native extension stacks, not every native-only runtime worker."]), filtered


def is_native_frame(frame):
    file = (frame.get("file") or "").lower()
    name = frame.get("name", "").lower()
    if file.endswith((".py", ".pyx")) or file.startswith(("<string>", "<stdin>", "<frozen")):
        return False
    return bool(file.endswith((".c", ".h", ".cpp", ".cc", ".rs"))
                or any(value in file + " " + name for value in
                       (".so", "::", "libcrypto", "libpython", "libamdhip", "pthread", "pyobject_", "_pyeval", "pbkdf", "openssl")))


def native_smoke_supported(document):
    summary, filtered = profile_summary(document, "pyspy_native_smoke_window")
    if not summary["generation_stack_samples"]:
        return False
    frames = document["shared"]["frames"]
    for profile in filtered["profiles"]:
        for sample in profile["samples"]:
            for index in sample:
                frame = frames[index]
                text = (frame["name"] + " " + (frame.get("file") or "")).lower()
                if is_native_frame(frame) and any(value in text for value in ("crypto", "pbkdf", "openssl")):
                    return True
    return False


def check_pair(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Incomplete py-spy run")
    smoke = json.loads((root / "smoke/native.speedscope.json").read_text())
    smoke_summary, _ = profile_summary(smoke, "pyspy_native_smoke_window")
    if not native_smoke_supported(smoke):
        raise ValueError("Native smoke profile did not resolve crypto native frames")
    rows = []
    identities, environments = set(), set()
    for variant in manifest["variants"]:
        controls = json.loads((root / variant / "control/worker.json").read_text())
        sampled = json.loads((root / variant / "native/worker.json").read_text())
        for mode, result in (("control", controls), ("native", sampled)):
            if result["status"] != "completed" or not result["runs"]:
                raise ValueError(f"Incomplete {variant} worker")
            if result["submission"] != variant or result["mode"] != mode:
                raise ValueError("Worker identity mismatch")
            identities.add(tuple(sorted(result["source"].items())))
            environments.add((result["torch"], result["hip"], result["device_name"], result["cpu_threads"],
                              result["backend"], result["layout"], result["tokens"], result["load"],
                              result["cpu_interop_threads"], result["float32_matmul_precision"], result["matmul_allow_tf32"],
                              tuple(result["cpu_affinity"] or []), tuple(sorted(result["runtime_environment"].items()))))
            expected = result["batch_size"] * result["tokens"]
            if any(item["same"] != item["total"] or item["total"] != expected for item in result["runs"]):
                raise ValueError("Generation mismatch")
        document = json.loads((root / variant / "native/native.speedscope.json").read_text())
        summary, filtered = profile_summary(document)
        if not summary["generation_stack_samples"]:
            raise ValueError("No generation samples; cannot report startup as inference")
        folder = root / variant / "native"
        (folder / "generation.speedscope.json").write_text(json.dumps(filtered), encoding="utf-8")
        (folder / "stack-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        control_s = statistics.median(row["wall_s"] for row in controls["runs"])
        sample_s = statistics.median(row["wall_s"] for row in sampled["runs"])
        rows.append(dict(variant=variant, control_median_wall_s=control_s,
                         native_sampled_median_wall_s=sample_s, sampled_to_control_ratio=sample_s / control_s,
                         control_main_thread_cpu_s_per_step=statistics.median(row["main_thread_cpu_s"] for row in controls["runs"]) / controls["tokens"],
                         sampled_main_thread_cpu_s_per_step=statistics.median(row["main_thread_cpu_s"] for row in sampled["runs"]) / sampled["tokens"],
                         control_main_thread_cpu_per_wall=statistics.median(row["main_thread_cpu_s"] / row["wall_s"] for row in controls["runs"]),
                         native_profile_status=("native_symbol_families_observed" if summary["nonexclusive_native_stack_presence_hints"] else
                                                "native_frames_without_recognized_families" if summary["generation_samples_with_native_frame"] else "unresolved"),
                         stack_summary=summary))
    if identities != {tuple(sorted(manifest["source"].items()))} or len(environments) != 1:
        raise ValueError("Mixed source or worker configurations")
    report = dict(purpose="independent_native_stack_sampling_not_benchmark", variants=rows,
                  native_smoke=smoke_summary, source=manifest["source"])
    (root / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    from run_storage import set_run_permissions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check_pair(args.run), indent=2))
    finally:
        set_run_permissions(args.run)
