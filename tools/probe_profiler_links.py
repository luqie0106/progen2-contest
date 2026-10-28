#!/usr/bin/env python3
"""Small DCU diagnostic for native module -> CPU event -> device links.

No ProGen2 weights or Chrome trace required. Prints JSON to stdout.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from profile_inference import ModuleScopes
from module_report import write_module_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--report-dir', help='Also write module CSVs for this small-model probe')
    args = parser.parse_args()
    import torch
    from torch.profiler import profile, ProfilerActivity, record_function

    device = torch.device(args.device)
    supported = torch.profiler.supported_activities()
    info = {'torch': torch.__version__, 'hip': torch.version.hip,
            'device': str(device), 'kineto_available': torch.profiler.kineto_available(),
            'supported_activities': sorted(str(a) for a in supported)}
    print('Probe environment: ' + json.dumps(info), flush=True)
    activities = [ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(ProfilerActivity.CUDA)
    if not set(activities).issubset(supported):
        raise RuntimeError('Requested profiler activities unsupported; no fallback performed')

    model = torch.nn.Sequential(torch.nn.Sequential(
        torch.nn.Linear(32, 32), torch.nn.ReLU()), torch.nn.Linear(32, 32)).to(device).eval()
    x = torch.randn(2, 32, device=device)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        model(x)
        sync()
        scopes = ModuleScopes(model, torch, record_function)
        try:
            print('BEGIN small-model profile (2 forwards)', flush=True)
            with profile(activities=activities) as prof:
                model(x)
                model(x)
                sync()
            print('END profile; reading native event links', flush=True)
        finally:
            scopes.close()

    events = prof.events()  # Parse only once; reuse this event tree.
    cpu = [e for e in events if e.device_type == torch.autograd.DeviceType.CPU]
    modules = [e for e in cpu if e.name.startswith('module::')]
    by_id = {}
    for e in cpu:
        by_id.setdefault(e.id, []).append(e)

    def owner(event):
        while event is not None:
            if event.name.startswith('module::'):
                return event.name
            event = getattr(event, 'cpu_parent', None)
        return None

    info.update(cpu_events=len(cpu), module_events=len(modules),
                module_calls=dict(Counter(e.name for e in modules)),
                cpu_events_with_module_owner=sum(owner(e) is not None for e in cpu),
                module_parent_examples=[{'name': e.name, 'id': e.id,
                    'cpu_parent': getattr(getattr(e, 'cpu_parent', None), 'name', None)}
                    for e in modules[:6]],
                attached_kernel_count=sum(len(getattr(e, 'kernels', [])) for e in cpu))
    result = getattr(getattr(prof, 'profiler', None), 'kineto_results', None)
    info['raw_kineto_available'] = result is not None
    raw = None
    if result is not None:
        raw = result.events()
        device_events = [e for e in raw if str(e.device_type()).split('.')[-1] in ('CUDA', 'HIP')]
        info['raw_device_events'] = len(device_events)
        if device_events:
            sample = device_events[0]
            fields = ('correlation_id', 'linked_correlation_id', 'device_index', 'device_resource_id',
                      'start_ns', 'duration_ns', 'name')
            info['raw_device_methods'] = [name for name in fields if callable(getattr(sample, name, None))]
            info['raw_device_examples'] = [{name: getattr(e, name)() for name in info['raw_device_methods']}
                                           for e in device_events[:3]]
            if callable(getattr(sample, 'linked_correlation_id', None)):
                linked = 0
                owned = 0
                examples = []
                for e in device_events:
                    matches = by_id.get(e.linked_correlation_id(), [])
                    if len(matches) != 1:
                        continue
                    linked += 1
                    module = owner(matches[0])
                    if module is not None:
                        owned += 1
                        if len(examples) < 5:
                            examples.append({'device_event': e.name(), 'cpu_event': matches[0].name,
                                             'linked_id': e.linked_correlation_id(), 'module': module})
                info['device_events_with_unique_cpu_link'] = linked
                info['device_events_with_module_owner'] = owned
                info['link_examples'] = examples
    if args.report_dir:
        directory = Path(args.report_dir).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        info['module_report'] = write_module_report(directory, 'probe', events, scopes.labels, raw,
                                                    device.type == 'cuda', 'dcu_self', 30)
        info['report_dir'] = str(directory)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    main()
