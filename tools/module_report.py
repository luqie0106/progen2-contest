"""Module reports from native CPU parents and raw Kineto correlation links.

No model-specific guesses, timestamp-based device ownership, or trace export.
"""
from collections import Counter, defaultdict
import csv
from hierarchy_report import Hierarchy


MODULE_FIELDS = [
    'module_path', 'module_type', 'calls', 'cpu_total_us', 'cpu_self_us',
    'dcu_total_us', 'dcu_self_us', 'cpu_total_pct', 'cpu_self_pct',
    'dcu_total_pct', 'dcu_self_pct', 'attribution_status',
]
OP_FIELDS = ['module_path', 'operator_name', 'calls', 'cpu_total_us', 'cpu_self_us',
             'dcu_total_us', 'dcu_self_us', 'attribution_status']


def device_kind(event):
    return str(event.device_type).split('.')[-1].upper()


def union_us(intervals):
    """Length of an interval union, so overlapping child ranges count once."""
    end = float('-inf')
    total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def interval(event):
    return event.time_range.start, event.time_range.end


def exclusive_us(event, children):
    start, end = interval(event)
    return end - start - union_us(
        (max(start, child.time_range.start), min(end, child.time_range.end))
        for child in children if child.time_range.end > start and child.time_range.start < end)


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cpu_link_index(cpu, raw_events):
    """Keep Kineto frontend IDs separate from runtime IDs (PyTorch 2.4.1).

    Exact CPU ID/thread/name joins raw and parsed CPU records; it never matches
    kernel names or uses GPU timestamps to infer ownership.
    """
    all_cpu = defaultdict(list)
    for event in cpu:
        all_cpu[event.id].append(event)
    frontend = set()
    raw_cpu_count = 0
    fields_available = True
    for event in raw_events:
        if str(event.device_type()).split('.')[-1].upper() != 'CPU':
            continue
        raw_cpu_count += 1
        if not all(callable(getattr(event, field, None)) for field in
                   ('correlation_id', 'linked_correlation_id', 'start_thread_id', 'name')):
            fields_available = False
            continue
        if event.linked_correlation_id() == 0:
            frontend.add((event.correlation_id(), event.start_thread_id(), event.name()))
    if not raw_cpu_count or not fields_available:
        return all_cpu, all_cpu, 'unique_cpu_id_without_frontend_metadata'
    selected = defaultdict(list)
    for event in cpu:
        if (event.id, event.thread, event.name) in frontend:
            selected[event.id].append(event)
    return selected, all_cpu, 'kineto_frontend_linked_id_zero'


def build_module_report(events, labels, raw_events=None, device_requested=True, hierarchy=None):
    """Return module rows, nearest-module operator rows and attribution diagnostics.

    labels maps exact labels installed by ModuleScopes to (path, type).
    raw_events is the unmodified kineto_results.events() collection, when exposed.
    """
    cpu = [e for e in events if device_kind(e) == 'CPU' and not e.is_async]
    modules = {id(e): e for e in cpu if e.name in labels}
    has_tree = all(hasattr(e, 'cpu_parent') for e in cpu)
    owners = {}

    def owner(event):
        chain = []
        while event is not None and id(event) not in owners and id(event) not in modules:
            chain.append(event)
            event = getattr(event, 'cpu_parent', None)
        found = (event if id(event) in modules else owners.get(id(event))) if event is not None else None
        for item in chain:
            owners[id(item)] = found
        return found

    parents = {key: owner(getattr(e, 'cpu_parent', None)) for key, e in modules.items()}
    children = defaultdict(list)
    roots = defaultdict(list)
    rows = {}
    for key, event in modules.items():
        path, kind = labels[event.name]
        row = rows.setdefault(path, dict(module_path=path, module_type=kind, calls=0,
                                        cpu_total_us=0.0, cpu_self_us=0.0,
                                        dcu_total_us=None, dcu_self_us=None))
        row['calls'] += 1
        row['cpu_total_us'] += event.time_range.elapsed_us()
        parent = parents[key]
        if parent is None:
            roots[(event.thread, getattr(event, 'node_id', -1))].append(interval(event))
        else:
            children[id(parent)].append(event)
    for key, event in modules.items():
        row = rows[labels[event.name][0]]
        if has_tree:
            row['cpu_self_us'] += exclusive_us(event, children[key])
        else:
            row['cpu_self_us'] = None

    # These are nearest-module CPU events, not inclusive module scope times.
    op_rows = {}
    op_keys = {}
    annotation_names = set(labels) | {'contest_generate'}
    for event in cpu:
        module = owner(event)
        if (module is None or id(event) in modules or event.name in annotation_names
                or getattr(event, 'scope', 0) != 0):
            continue
        key = (labels[module.name][0], event.name)
        op_keys[id(event)] = key
        row = op_rows.setdefault(key, dict(module_path=key[0], operator_name=key[1], calls=0,
                                          cpu_total_us=0.0, cpu_self_us=0.0,
                                          dcu_total_us=None, dcu_self_us=None))
        row['calls'] += 1
        row['cpu_total_us'] += event.time_range.elapsed_us()
        if has_tree:
            row['cpu_self_us'] += exclusive_us(event, [child for child in event.cpu_children
                                                      if not child.is_async and device_kind(child) == 'CPU'])
        else:
            row['cpu_self_us'] = None

    if hierarchy is not None:
        hierarchy.prepare(cpu, modules, parents, children, labels, owner, has_tree)
    counts = Counter()
    device_denominator = 0.0
    module_device = defaultdict(lambda: [0.0, 0.0])  # total, self
    op_device = defaultdict(lambda: [0.0, 0.0])
    link_policy = 'not_available'
    if device_requested and raw_events is not None and has_tree:
        by_correlation, all_cpu, link_policy = cpu_link_index(cpu, raw_events)
        seen = set()
        name_ids = {}
        for raw in raw_events:
            if str(raw.device_type()).split('.')[-1].upper() not in {'CUDA', 'HIP'}:
                continue
            # HIP also emits GPU user annotation ranges. They are not kernels.
            name = raw.name()
            if name in annotation_names:
                counts['excluded_device_annotations'] += 1
                continue
            required = ('linked_correlation_id', 'correlation_id', 'start_ns', 'duration_ns',
                        'device_index', 'device_resource_id')
            if not all(callable(getattr(raw, name, None)) for name in required):
                counts['missing_link_fields'] += 1
                continue
            # Long templated kernel names are shared, not retained per activity.
            name_id = name_ids.setdefault(name, len(name_ids))
            identity = tuple(getattr(raw, field)() for field in required) + (name_id,)
            if identity in seen:
                counts['duplicate_device_records'] += 1
                continue
            seen.add(identity)
            counts['unique_device_events'] += 1
            duration = raw.duration_ns() / 1000.0
            device_denominator += duration
            link = raw.linked_correlation_id()
            matches = by_correlation.get(link, [])
            if len(all_cpu.get(link, [])) > 1:
                counts['cpu_id_collision_events'] += 1
                if len(matches) == 1:
                    counts['namespace_resolved_device_events'] += 1
            if len(matches) != 1:
                reason = 'ambiguous_cpu_links' if matches else 'missing_cpu_links'
                counts[reason] += 1
                if hierarchy is not None:
                    hierarchy.device(None, None, name, duration, reason)
                continue
            event = matches[0]
            counts['unique_cpu_links'] += 1
            module = owner(event)
            if module is None:
                counts['outside_module_events'] += 1
                if hierarchy is not None:
                    hierarchy.device(event, None, name, duration, 'outside_module')
                continue
            counts['owned_device_events'] += 1
            if hierarchy is not None:
                hierarchy.device(event, module, name, duration, 'owned')
            module_device[labels[module.name][0]][1] += duration
            # A repeated path in a recursive module still receives this event once.
            visited_paths = set()
            current = module
            while current is not None:
                path = labels[current.name][0]
                if path not in visited_paths:
                    module_device[path][0] += duration
                    visited_paths.add(path)
                current = parents[id(current)]
            if id(event) in op_keys:
                counts['operator_linked_device_events'] += 1
                op_device[op_keys[id(event)]][1] += duration
            visited_ops = set()
            while event is not None and id(event) not in modules:
                key = op_keys.get(id(event))
                if key is not None and key not in visited_ops:
                    op_device[key][0] += duration
                    visited_ops.add(key)
                event = event.cpu_parent

    unresolved = sum(counts[k] for k in ('missing_cpu_links', 'ambiguous_cpu_links', 'missing_link_fields'))
    if not device_requested:
        status = 'not_requested'
    elif not counts['owned_device_events']:
        status = 'unavailable'
    else:
        status = 'partial' if unresolved else 'correlated'
    cpu_denominator = sum(union_us(ranges) for ranges in roots.values()) if has_tree else None
    for collection, values in ((rows, module_device), (op_rows, op_device)):
        for key, row in collection.items():
            if status == 'correlated' or (status == 'partial' and key in values):
                row['dcu_total_us'], row['dcu_self_us'] = values[key]
            row['attribution_status'] = f"cpu_{'scope_tree' if has_tree else 'tree_unavailable'};dcu_{status}"
    for row in rows.values():
        for kind, denominator in (('cpu', cpu_denominator), ('dcu', device_denominator)):
            for scope in ('total', 'self'):
                value = row[f'{kind}_{scope}_us']
                row[f'{kind}_{scope}_pct'] = (100 * value / denominator
                    if value is not None and denominator and (kind == 'cpu' or status == 'correlated') else None)
    diagnostics = {
        'cpu_definition': 'sum of per-call synchronous module scope durations; self subtracts union of direct child module ranges',
        'module_ops_definition': 'nearest-module synchronous CPU events with scope=FUNCTION; total may nest, self subtracts direct CPU children',
        'dcu_definition': 'unique raw device activity duration via linked_correlation_id -> unique CPU event id -> native cpu_parent module',
        'dcu_duration_is_wall_time': False,
        'cpu_pct_denominator_us': cpu_denominator,
        'cpu_pct_denominator': 'union of root module intervals per thread/node, summed across threads/nodes',
        'dcu_pct_denominator_us': device_denominator if status == 'correlated' else None,
        'dcu_pct_denominator': 'sum of unique captured non-annotation device activity durations, including outside-module activities; blank for partial/unavailable',
        'dcu_status': status, 'cpu_tree_available': has_tree,
        'cpu_link_policy': link_policy,
        'raw_kineto_available': raw_events is not None,
        'module_invocations': len(modules), 'module_paths': len(rows),
        'event_counts': dict(counts),
    }
    return list(rows.values()), list(op_rows.values()), diagnostics


def write_module_report(run, load_id, events, labels, raw_events, device_requested, sort, top,
                        expand=None, kernels=False):
    hierarchy = Hierarchy(expand)
    modules, ops, diagnostics = build_module_report(events, labels, raw_events, device_requested, hierarchy)
    field = sort + '_us' if sort != 'calls' else 'calls'
    if modules and not any(row[field] is not None for row in modules):
        field = 'cpu_self_us'
        print(f'Module sort {sort} unavailable; using cpu_self', flush=True)
    modules.sort(key=lambda row: row[field] if row[field] is not None else -1, reverse=True)
    write_csv(run / f'{load_id}.modules.csv', MODULE_FIELDS, modules)
    write_csv(run / f'{load_id}.module_ops.csv', OP_FIELDS, ops)
    diagnostics['effective_sort'] = field
    diagnostics['hierarchy'] = hierarchy.write(run, load_id, diagnostics, modules, ops, field, top, kernels)
    if not modules or diagnostics['dcu_status'] in {'unavailable', 'partial'}:
        print(f"WARNING: module invocations={diagnostics['module_invocations']}, paths={len(modules)}, "
              f"DCU attribution={diagnostics['dcu_status']}; "
              'inspect module_report metadata before interpreting missing or partial values.', flush=True)
    return diagnostics
