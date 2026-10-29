"""KV-specific profiling entry point.

KVAppendScope and GenerationPhase are diagnostic scopes, not nn.Modules.
Run only on the DCU server. This is not a benchmark entry point.
"""

from __future__ import annotations

import profile_inference as profiler


# 将已有 record_function 标注纳入报表。
# 这些是诊断范围，不是真正的模型子模块。
SCOPE_LABELS = {
    "kv_cache.append": ("kv_cache.append", "KVAppendScope"),
    "phase.prefill": ("phase.prefill", "GenerationPhase"),
    "phase.decode": ("phase.decode", "GenerationPhase"),
}

_original_write_events = profiler.write_events
_original_write_device_events = profiler.write_device_events
_original_write_module_report = profiler.write_module_report


def write_events(path, events, device_requested=True):
    # 聚合事件中可能同时存在同名 CPU 范围和设备标注。
    # 只排除这三个名称的设备标注，保留 CPU 范围和真实算子。
    events = [
        event
        for event in events
        if not (
            str(event.device_type).split(".")[-1].upper()
            in {"CUDA", "HIP"}
            and event.key in SCOPE_LABELS
        )
    ]
    return _original_write_events(path, events, device_requested)


def write_device_events(path, events, annotation_names=()):
    return _original_write_device_events(
        path,
        events,
        set(annotation_names) | set(SCOPE_LABELS),
    )


def write_module_report(
    run,
    load_id,
    events,
    labels,
    raw_events,
    device_requested,
    sort,
    top,
    expand=None,
    kernels=False,
):
    # 复用原有 cpu_parent 和 correlation 归属规则。
    # 原有报表会排除 labels 中这些名称的设备侧标注。
    labels = {**labels, **SCOPE_LABELS}
    report = _original_write_module_report(
        run,
        load_id,
        events,
        labels,
        raw_events,
        device_requested,
        sort,
        top,
        expand,
        kernels,
    )
    report["diagnostic_scopes"] = SCOPE_LABELS
    return report


def main():
    profiler.write_events = write_events
    profiler.write_device_events = write_device_events
    profiler.write_module_report = write_module_report
    profiler.main()


if __name__ == "__main__":
    main()