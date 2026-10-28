#!/usr/bin/env python3
"""Run existing profiler once and save evidence for ambiguous CPU correlations.

Accepts profile_inference.py arguments. Requires --module-report for diagnostics.
Does not change attribution, export a trace, or run an additional inference pass.
"""
from collections import Counter, defaultdict
import json

import profile_inference as profiler
from module_report import device_kind, write_csv


def raw_value(event, name):
    method = getattr(event, name, None)
    return method() if callable(method) else None


def diagnose(run, load_id, events, labels, raw_events):
    if raw_events is None:
        return {'status': 'unavailable', 'reason': 'raw Kineto events unavailable'}
    cpu = defaultdict(list)
    raw_cpu = defaultdict(list)
    for event in events:
        if device_kind(event) == 'CPU' and not event.is_async:
            cpu[event.id].append(event)
    for event in raw_events:
        if str(event.device_type()).split('.')[-1].upper() == 'CPU':
            raw_cpu[event.correlation_id()].append(event)
    annotations = set(labels) | {'contest_generate'}
    seen = set()
    names = {}
    activities = []
    affected = set()
    signatures = Counter()
    for event in raw_events:
        if str(event.device_type()).split('.')[-1].upper() not in ('CUDA', 'HIP'):
            continue
        name = event.name()
        if name in annotations:
            continue
        fields = ('linked_correlation_id', 'correlation_id', 'start_ns', 'duration_ns',
                  'device_index', 'device_resource_id')
        if not all(callable(getattr(event, field, None)) for field in fields):
            continue  # Unavailable fields are already reported by the normal profiler.
        name_id = names.setdefault(name, len(names))
        identity = tuple(getattr(event, field)() for field in fields) + (name_id,)
        if identity in seen:
            continue
        seen.add(identity)
        link = event.linked_correlation_id()
        candidates = cpu.get(link, [])
        if len(candidates) < 2:
            continue
        affected.add(link)
        signature = ' + '.join(sorted(f'{e.name} (scope={e.scope})' for e in candidates))
        signatures[signature] += 1
        activities.append(dict(linked_correlation_id=link, candidate_count=len(candidates),
                               kernel_name=name, correlation_id=event.correlation_id(),
                               duration_us=event.duration_ns()/1000, start_ns=event.start_ns(),
                               device_index=event.device_index(), resource_id=event.device_resource_id()))

    candidates = []
    raw_candidates = []
    for link in sorted(affected):
        for index, event in enumerate(cpu[link]):
            module = event
            while module is not None and module.name not in labels:
                module = module.cpu_parent
            parent = event.cpu_parent
            candidates.append(dict(correlation_id=link, candidate=index, name=event.name,
                                   scope=event.scope, thread=event.thread,
                                   node_id=getattr(event, 'node_id', None),
                                   parent_name=parent.name if parent is not None else None,
                                   parent_id=parent.id if parent is not None else None,
                                   module_path=labels[module.name][0] if module is not None else None,
                                   start_us=event.time_range.start, end_us=event.time_range.end,
                                   attached_kernels=len(getattr(event, 'kernels', []))))
        for index, event in enumerate(raw_cpu.get(link, [])):
            raw_candidates.append(dict(correlation_id=link, candidate=index,
                                       **{field: raw_value(event, field) for field in (
                                           'name', 'linked_correlation_id', 'scope', 'is_async',
                                           'start_thread_id', 'end_thread_id', 'start_ns', 'duration_ns')}))
    write_csv(run / f'{load_id}.ambiguous_devices.csv',
              ['linked_correlation_id', 'candidate_count', 'kernel_name', 'correlation_id',
               'duration_us', 'start_ns', 'device_index', 'resource_id'], activities)
    write_csv(run / f'{load_id}.ambiguous_cpu.csv',
              ['correlation_id', 'candidate', 'name', 'scope', 'thread', 'node_id',
               'parent_name', 'parent_id', 'module_path', 'start_us', 'end_us', 'attached_kernels'], candidates)
    write_csv(run / f'{load_id}.ambiguous_raw_cpu.csv',
              ['correlation_id', 'candidate', 'name', 'linked_correlation_id', 'scope', 'is_async',
               'start_thread_id', 'end_thread_id', 'start_ns', 'duration_ns'], raw_candidates)
    summary = dict(status='collected', ambiguous_device_events=len(activities),
                   ambiguous_duration_us=sum(row['duration_us'] for row in activities),
                   colliding_cpu_ids=len(affected),
                   top_candidate_signatures=[dict(candidates=name, device_events=count)
                                             for name, count in signatures.most_common(10)])
    print('Ambiguous-link evidence: ' + json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    original = profiler.write_module_report

    def with_evidence(run, load_id, events, labels, raw_events, *args, **kwargs):
        evidence = diagnose(run, load_id, events, labels, raw_events)
        result = original(run, load_id, events, labels, raw_events, *args, **kwargs)
        if evidence['status'] == 'collected':
            counts = result['event_counts']
            evidence['matches_report_count'] = (
                evidence['ambiguous_device_events'] == counts.get('cpu_id_collision_events', 0))
            evidence['namespace_resolved_device_events'] = counts.get('namespace_resolved_device_events', 0)
            evidence['remaining_ambiguous_device_events'] = counts.get('ambiguous_cpu_links', 0)
            evidence['cpu_link_policy'] = result['cpu_link_policy']
        (run / f'{load_id}.link_diagnostic.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
        result['link_diagnostic'] = evidence
        print('Namespace resolution: ' + json.dumps({key: evidence.get(key) for key in (
            'cpu_link_policy', 'namespace_resolved_device_events', 'remaining_ambiguous_device_events',
            'matches_report_count')}), flush=True)
        return result

    profiler.write_module_report = with_evidence
    try:
        profiler.main()
    finally:
        profiler.write_module_report = original


if __name__ == '__main__':
    main()
