"""Grouped presentation of the native module/Function/device event hierarchy."""
from collections import defaultdict
import csv
import math

TIMES = ('cpu_total_us', 'cpu_self_us', 'dcu_total_us', 'dcu_self_us')
FIELDS = ['view', 'node_id', 'parent_id', 'kind', 'name', 'module_type', 'module_paths',
          'calls', *TIMES, *[key.replace('_us', '_avg_us') for key in TIMES],
          'attribution_status']


def union_us(ranges):
    end = float('-inf')
    total = 0.0
    for start, stop in sorted(ranges):
        total += max(0.0, stop - max(end, start))
        end = max(end, stop)
    return total


def self_us(event, children):
    start, end = event.time_range.start, event.time_range.end
    return end - start - union_us((max(start, c.time_range.start), min(end, c.time_range.end))
                                 for c in children if c.time_range.end > start and c.time_range.start < end)


def new_row(name, kind, module_type=''):
    return dict(name=name, kind=kind, module_type=module_type, calls=0,
                cpu_total_us=None, cpu_self_us=None, dcu_total_us=None, dcu_self_us=None)


def number(value, partial=False):
    return 'n/a' if value is None else f'{value:.2f}' + ('*' if partial else '')


def format_row(row, partial):
    times = ' '.join(f'{number(row[key], partial and key.startswith("dcu")):>13}' for key in TIMES)
    averages = ' '.join(f'{number(row[key.replace("_us", "_avg_us")], partial and key.startswith("dcu")):>13}'
                        for key in TIMES)
    return f"calls={row['calls']:<6} {times} | avg/call {averages}"


def category_table(rows, partial, averages=False, title=None, name_heading='Module type'):
    title = title or ('Mean per call (us)' if averages else 'Module totals (us)')
    headings = ('CPU Total', 'CPU Self', 'DCU Total', 'DCU Self')
    lines = [title, f"{name_heading:24} {'Calls':>7}" + ''.join(f' {name:>11}' for name in headings)]
    for row in rows:
        name = row['name'] if len(row['name']) <= 24 else row['name'][:23] + '~'
        values = [number(row[key.replace('_us', '_avg_us') if averages else key],
                         partial and key.startswith('dcu')) for key in TIMES]
        lines.append(f"{name:24} {row['calls']:7d}" + ''.join(f' {value:>11}' for value in values))
    return lines


def direct_ops_by_type(module_rows, op_rows):
    """Presentation only: module_ops already excludes every child module's ops."""
    types = {row['module_path']: row['module_type'] for row in module_rows}
    grouped = defaultdict(dict)
    for row in op_rows:
        kind = types[row['module_path']]
        name = row['operator_name'] if row['operator_name'].startswith('aten::') else 'Other'
        target = grouped[kind].setdefault(name, dict(name=name, calls=0, cpu_self_us=None, dcu_self_us=None))
        target['calls'] += row['calls']
        for key in ('cpu_self_us', 'dcu_self_us'):
            if row[key] is not None:
                target[key] = (target[key] or 0) + row[key]
    return {kind: list(rows.values()) for kind, rows in grouped.items()}


def direct_ops_by_node(view):
    """Aggregate only Self values under the nearest native module context."""
    grouped = defaultdict(dict)
    for row in view.rows.values():
        if row['kind'] not in ('aten', 'other_function'):
            continue
        parent = row['parent_id']
        while parent and view.rows[parent]['kind'] != 'module':
            parent = view.rows[parent]['parent_id']
        if not parent:
            continue
        name = row['name'] if row['kind'] == 'aten' else 'Other'
        target = grouped[parent].setdefault(name, dict(name=name, calls=0, cpu_self_us=None, dcu_self_us=None))
        target['calls'] += row['calls']
        for key in ('cpu_self_us', 'dcu_self_us'):
            if row[key] is not None:
                target[key] = (target[key] or 0) + row[key]
    return {node: list(rows.values()) for node, rows in grouped.items()}


def direct_op_lines(title, module, rows, partial):
    lines = [f'{title} - Direct ATen operators (nearest module only)',
             '  CPU Total / Self (us): ' + number(module['cpu_total_us']) + ' / ' + number(module['cpu_self_us']),
             '  DCU Total / Self (us): ' + number(module['dcu_total_us'], partial) + ' / ' + number(module['dcu_self_us'], partial),
             f"  {'Operator':30} {'Calls':>7} {'CPU Self us':>13} {'DCU Self us':>13}"]
    field = 'dcu_self_us' if any(row['dcu_self_us'] is not None for row in rows) else 'cpu_self_us'
    for row in sorted(rows, key=lambda row: row[field] if row[field] is not None else -1, reverse=True):
        name = row['name'] if len(row['name']) <= 30 else row['name'][:29] + '~'
        lines.append(f"  {name:30} {row['calls']:7d} {number(row['cpu_self_us']):>13} "
                     f"{number(row['dcu_self_us'], partial):>13}")
    if not rows:
        lines.append('  No direct Function events recorded (empty leaf or child-only execution).')
    if any(row['name'] == 'Other' for row in rows):
        lines.append('  Other = non-ATen CPU Function events, not inferred RoPE/KV work.')
    if module['dcu_self_us'] is not None:
        without_function = module['dcu_self_us'] - sum(row['dcu_self_us'] or 0 for row in rows)
        if without_function > 1e-5:
            lines.append('  Module-owned DCU without Function link: ' + number(without_function, partial) + ' us')
    return lines


def module_section(module, operators, components, partial):
    lines = []
    if components:
        lines = [module['name'] + ' - actual child modules']
        lines += category_table(components, partial,
                                title='Child modules (inclusive; not added to Direct Self)', name_heading='Component')
        lines.append('')
    return lines + direct_op_lines(module['name'], module, operators, partial)


class View:
    def __init__(self, name):
        self.name = name
        self.rows = {}
        self.index = {}
        self.module_nodes = {}
        self.op_nodes = {}
        self.ranges = defaultdict(lambda: defaultdict(list))
        self.paths = defaultdict(set)
        self.seen_device_nodes = set()

    def node(self, parent, kind, name, module_type=''):
        key = (parent, kind, name, module_type)
        if key not in self.index:
            node_id = f'{self.name}:{len(self.rows)}'
            self.index[key] = node_id
            self.rows[node_id] = dict(new_row(name, kind, module_type), view=self.name,
                                      node_id=node_id, parent_id=parent or '')
        return self.index[key]

    def cpu(self, node, event, exclusive):
        row = self.rows[node]
        row['calls'] += 1
        self.ranges[node][(event.thread, getattr(event, 'node_id', -1))].append(
            (event.time_range.start, event.time_range.end))
        if exclusive is not None:
            row['cpu_self_us'] = (row['cpu_self_us'] or 0) + exclusive

    def device_value(self, node, duration, scope):
        self.seen_device_nodes.add(node)
        key = f'dcu_{scope}_us'
        self.rows[node][key] = (self.rows[node][key] or 0) + duration

    def device(self, event, module, name, duration, reason):
        module_node = self.module_nodes.get(id(module))
        if self.name == 'detail' and module_node is None:
            return
        if module_node is not None:
            self.device_value(module_node, duration, 'self')
            current = module_node
            while current:
                self.device_value(current, duration, 'total')
                current = self.rows[current]['parent_id']
            op_node = self.op_nodes.get(id(event))
            if op_node is None:
                op_node = self.node(module_node, 'other', 'Unattributed/Other (no Function link)')
                self.rows[op_node]['calls'] += 1
                self.device_value(op_node, duration, 'self')
                self.device_value(op_node, duration, 'total')
            else:
                self.device_value(op_node, duration, 'self')
                current = op_node
                while current and self.rows[current]['kind'] != 'module':
                    self.device_value(current, duration, 'total')
                    current = self.rows[current]['parent_id']
        else:
            root = self.node(None, 'other', 'Unattributed/Other')
            self.device_value(root, duration, 'total')
            op_node = self.op_nodes.get(id(event))
            if op_node is not None:
                self.device_value(op_node, duration, 'self')
                current = op_node
                while current != root:
                    self.device_value(current, duration, 'total')
                    current = self.rows[current]['parent_id']
            else:
                op_node = self.node(root, 'other', reason)
                self.rows[op_node]['calls'] += 1
                self.device_value(op_node, duration, 'self')
                self.device_value(op_node, duration, 'total')
        kernel = self.node(op_node, 'kernel', name)
        self.rows[kernel]['calls'] += 1
        self.device_value(kernel, duration, 'total')
        self.device_value(kernel, duration, 'self')

    def finish(self, status, tree_available):
        for node, row in self.rows.items():
            if node in self.ranges:
                row['cpu_total_us'] = sum(union_us(ranges) for ranges in self.ranges[node].values())
            if status == 'correlated' or node in self.seen_device_nodes:
                for key in ('dcu_total_us', 'dcu_self_us'):
                    row[key] = row[key] or 0.0
            row['module_paths'] = ';'.join(sorted(self.paths[node]))
            row['attribution_status'] = f'cpu_{"scope_tree" if tree_available else "tree_unavailable"};dcu_{status}'
            for key in TIMES:
                row[key.replace('_us', '_avg_us')] = (row[key] / row['calls']
                                                       if row[key] is not None and row['calls'] else None)
        self.ranges.clear()


class Hierarchy:
    """Accumulates presentation groups during the existing attribution pass."""
    def __init__(self, expand=None):
        self.expand = expand
        self.views = [View('grouped')]
        if expand:
            self.views.append(View('detail'))
        self.categories = {}
        self.category_ranges = defaultdict(lambda: defaultdict(list))
        self.category_device = set()
        self.durations = defaultdict(float)

    def prepare(self, cpu, modules, parents, children, labels, owner, has_tree):
        self.parents, self.labels = parents, labels
        for event in modules.values():
            path, kind = labels[event.name]
            row = self.categories.setdefault(kind, new_row(kind, 'category', kind))
            row['calls'] += 1
            self.category_ranges[kind][(event.thread, getattr(event, 'node_id', -1))].append(
                (event.time_range.start, event.time_range.end))
            if has_tree:
                row['cpu_self_us'] = (row['cpu_self_us'] or 0) + self_us(event, children[id(event)])
        for view in self.views:
            def module_node(event):
                key = id(event)
                if key in view.module_nodes:
                    return view.module_nodes[key]
                path, kind = labels[event.name]
                parent = parents[key]
                parent_node = module_node(parent) if parent is not None else None
                if view.name == 'detail':
                    if path == self.expand:
                        parent_node = None
                    elif parent_node is None:
                        return None
                    role = path
                else:
                    role = path.rsplit('.', 1)[-1]
                    if role.isdigit():
                        role = '[*]'
                name = f'{role} [{kind}]'
                node = view.node(parent_node, 'module', name, kind)
                view.module_nodes[key] = node
                view.paths[node].add(path)
                return node

            for event in modules.values():
                node = module_node(event)
                if node is not None:
                    view.cpu(node, event, self_us(event, children[id(event)]) if has_tree else None)

            def op_node(event):
                if id(event) in view.op_nodes:
                    return view.op_nodes[id(event)]
                module = owner(event)
                parent_node = view.module_nodes.get(id(module))
                if view.name == 'detail' and parent_node is None:
                    return None
                if parent_node is None:
                    parent_node = view.node(None, 'other', 'Unattributed/Other')
                parent = getattr(event, 'cpu_parent', None)
                while parent is not None and id(parent) not in modules:
                    if id(parent) in functions and owner(parent) is module:
                        parent_node = op_node(parent)
                        break
                    parent = getattr(parent, 'cpu_parent', None)
                kind = 'aten' if event.name.startswith('aten::') else 'other_function'
                name = event.name if kind == 'aten' else f'Other: {event.name}'
                node = view.node(parent_node, kind, name)
                view.op_nodes[id(event)] = node
                if module is not None:
                    view.paths[node].add(labels[module.name][0])
                return node

            functions = {id(e) for e in cpu if e.name not in labels and e.name != 'contest_generate'
                         and getattr(e, 'scope', 0) == 0}
            for event in cpu:
                if id(event) in functions:
                    node = op_node(event)
                    if node is not None:
                        direct = [c for c in event.cpu_children if not c.is_async and
                                  str(c.device_type).split('.')[-1].upper() == 'CPU'] if has_tree else []
                        view.cpu(node, event, self_us(event, direct) if has_tree else None)

    def device(self, event, module, name, duration, reason):
        self.durations['captured_us'] += duration
        self.durations[reason + '_us'] += duration
        if event is not None:
            self.durations['cpu_linked_us'] += duration
        if module is not None:
            if id(event) in self.views[0].op_nodes:
                self.durations['function_linked_us'] += duration
            kind = self.labels[module.name][1]
            self.categories[kind]['dcu_self_us'] = (self.categories[kind]['dcu_self_us'] or 0) + duration
            seen = set()
            current = module
            while current is not None:
                kind = self.labels[current.name][1]
                if kind not in seen:
                    row = self.categories[kind]
                    row['dcu_total_us'] = (row['dcu_total_us'] or 0) + duration
                    self.category_device.add(kind)
                    seen.add(kind)
                current = self.parents[id(current)]
        for view in self.views:
            view.device(event, module, name, duration, reason)

    def write(self, run, load_id, diagnostics, module_rows, op_rows, field, top, kernels):
        status = diagnostics['dcu_status']
        counts = diagnostics['event_counts']
        eligible = counts.get('unique_device_events', 0)
        coverage_valid = eligible > 0 and not counts.get('missing_link_fields', 0)
        coverage = dict(
            cpu_link_event_rate=counts.get('unique_cpu_links', 0) / eligible if coverage_valid else None,
            module_event_rate=counts.get('owned_device_events', 0) / eligible if coverage_valid else None,
            cpu_link_duration_rate=self.durations['cpu_linked_us'] / self.durations['captured_us']
                if coverage_valid and self.durations['captured_us'] else None,
            module_duration_rate=self.durations['owned_us'] / self.durations['captured_us']
                if coverage_valid and self.durations['captured_us'] else None,
            durations_us=dict(self.durations),
        )
        grouped = self.views[0]
        if counts.get('missing_link_fields', 0):
            root = grouped.node(None, 'other', 'Unattributed/Other')
            node = grouped.node(root, 'unavailable', 'Unavailable link fields (raw records; uniqueness unknown)')
            # No trustworthy identity/duration: never invent kernel rows.
            grouped.rows[node]['calls'] = counts['missing_link_fields']
        for view in self.views:
            view.finish(status, diagnostics['cpu_tree_available'])
        module_self = sum(row['dcu_self_us'] or 0 for row in module_rows)
        op_self = sum(row['dcu_self_us'] or 0 for row in op_rows)
        kernel_sum = sum(row['dcu_self_us'] or 0 for row in grouped.rows.values() if row['kind'] == 'kernel')
        kernel_count = sum(row['calls'] for row in grouped.rows.values() if row['kind'] == 'kernel')
        owned = self.durations['owned_us']
        checks = dict(
            device_count_balanced=(eligible == counts.get('owned_device_events', 0) + counts.get('outside_module_events', 0)
                                   + counts.get('missing_cpu_links', 0) + counts.get('ambiguous_cpu_links', 0)),
            kernel_count_balanced=kernel_count == eligible,
            kernel_duration_balanced=math.isclose(kernel_sum, self.durations['captured_us'], rel_tol=1e-8, abs_tol=1e-5),
            module_self_balanced=math.isclose(module_self, owned, rel_tol=1e-8, abs_tol=1e-5),
            hierarchy_module_self_balanced=math.isclose(
                sum(row['dcu_self_us'] or 0 for row in grouped.rows.values() if row['kind'] == 'module'),
                owned, rel_tol=1e-8, abs_tol=1e-5),
            category_self_balanced=math.isclose(
                sum(row['dcu_self_us'] or 0 for row in self.categories.values()),
                owned, rel_tol=1e-8, abs_tol=1e-5),
            operator_self_balanced=math.isclose(op_self, self.durations['function_linked_us'],
                                                rel_tol=1e-8, abs_tol=1e-5),
            hierarchy_operator_self_balanced=math.isclose(
                sum(row['dcu_self_us'] or 0 for row in grouped.rows.values()
                    if row['kind'] in ('aten', 'other_function') and row['module_paths']),
                op_self, rel_tol=1e-8, abs_tol=1e-5),
            operator_self_not_exceeding_module=op_self <= owned + max(1e-5, owned * 1e-8),
        )
        available = eligible > 0
        accounting = dict(status=(('partial' if counts.get('missing_link_fields', 0) else 'pass')
                                  if all(checks.values()) else 'FAIL') if available else 'unavailable',
                          checks=checks if available else {}, module_self_us=module_self, operator_self_us=op_self,
                          kernel_duration_us=kernel_sum, kernel_events=kernel_count,
                          module_duration_without_function_link_us=owned - op_self)
        categories = list(self.categories.values())
        for row in categories:
            kind = row['module_type']
            row['cpu_total_us'] = sum(union_us(ranges) for ranges in self.category_ranges[kind].values())
            if status == 'correlated' or kind in self.category_device:
                row['dcu_self_us'] = row['dcu_self_us'] or 0.0
                row['dcu_total_us'] = row['dcu_total_us'] or 0.0
            for key in TIMES:
                row[key.replace('_us', '_avg_us')] = row[key] / row['calls'] if row[key] is not None else None
        self.category_ranges.clear()
        categories.sort(key=lambda row: row.get(field) if row.get(field) is not None else -1, reverse=True)
        partial = status == 'partial'
        rate = coverage['cpu_link_event_rate']
        module_rate = coverage['module_event_rate']
        duration_rate = coverage['module_duration_rate']
        header = [f'{load_id}: whole-model module categories; DCU attribution={status}',
                  f"CPU links: {counts.get('unique_cpu_links', 0)}/{eligible} "
                  f"({number(100 * rate) + '%' if rate is not None else 'n/a'}); "
                  f"module-owned: {counts.get('owned_device_events', 0)}/{eligible} "
                  f"({number(100 * module_rate) + '%' if module_rate is not None else 'n/a'})",
                  f"Duration coverage: module-owned {self.durations['owned_us']:.2f}/"
                  f"{self.durations['captured_us']:.2f}us "
                  f"({number(100 * duration_rate) + '%' if duration_rate is not None else 'n/a'}); "
                  'denominator = identified captured activities',
                  f"Unresolved: missing={counts.get('missing_cpu_links', 0)}, ambiguous={counts.get('ambiguous_cpu_links', 0)}, "
                  f"missing-fields={counts.get('missing_link_fields', 0)}; outside-module={counts.get('outside_module_events', 0)}",
                  f"Accounting={accounting['status']}: module Self={module_self:.2f}us; "
                  f"operator Self={op_self:.2f}us; unique device activities={kernel_count}, duration={kernel_sum:.2f}us",
                  'Columns (us): CPU Total/Self, DCU Total/Self | per-call means in the same order.',
                  'Totals are inclusive. Never sum parent and child totals, or totals across module categories.',
                  'Module Self excludes child modules; Function Self excludes child CPU events. Kernel rows are activity durations.',
                  'Category/group CPU Total uses interval unions per thread/node; mean = displayed value / calls.',
                  '* = known partial device duration, NOT a complete total; n/a = unavailable. Device duration is not wall time.',
                  'RoPE/KV and QK vs AV are not inferred: unidentified work retains ATen names or Unattributed/Other.']
        policy_lines = ['CPU link policy: ' + diagnostics['cpu_link_policy'],
                        f"ID collision activities={counts.get('cpu_id_collision_events', 0)}, "
                        f"namespace-resolved={counts.get('namespace_resolved_device_events', 0)}"]
        header += policy_lines
        direct = direct_ops_by_type(module_rows, op_rows)
        components = defaultdict(list)
        children_by_node = defaultdict(list)
        roles = defaultdict(list)
        for row in grouped.rows.values():
            if row['kind'] == 'module':
                roles[row['module_type']].append(row)
                if row['parent_id']:
                    parent = grouped.rows[row['parent_id']]
                    components[parent['module_type']].append(row)
                    children_by_node[row['parent_id']].append(row)
        node_operators = direct_ops_by_node(grouped)

        def category_lines(category):
            kind = category['module_type']
            if len(roles[kind]) <= 1:
                return module_section(category, direct.get(kind, []), components[kind], partial)
            lines = [kind + ' - operators by actual module role']
            lines += category_table(roles[kind], partial,
                                    title='Role scopes (inclusive; do not sum parent/child totals)', name_heading='Role')
            for role in roles[kind]:
                parent = grouped.rows.get(role['parent_id'])
                context = parent['module_type'] + ' / ' if parent is not None else ''
                title = kind + ' / ' + context + role['name']
                lines += [''] + module_section(dict(role, name=title),
                                               node_operators.get(role['node_id'], []),
                                               children_by_node[role['node_id']], partial)
            return lines

        summary = header + ['\nModule categories (ranked by ' + field + '):']
        summary += category_table(categories, partial) + [''] + category_table(categories, partial, averages=True)
        for category in categories:
            summary += [''] + category_lines(category)
        focused = next((row for row in module_rows if row['module_path'] == self.expand), None)
        focus_lines = []
        if focused is not None:
            # The same grouping rule also combines runtime Function names for a selected path.
            focused_direct = direct_ops_by_type([focused], [row for row in op_rows if row['module_path'] == self.expand])
            detail = self.views[1]
            focus_children = []
            for row in detail.rows.values():
                if row['kind'] == 'module' and row['parent_id'] and not detail.rows[row['parent_id']]['parent_id']:
                    role = row['module_paths'].rsplit('.', 1)[-1]
                    focus_children.append(dict(row, name=f"{role} [{row['module_type']}]"))
            focus_lines = module_section(dict(focused, name=self.expand),
                                         focused_direct.get(focused['module_type'], []), focus_children, partial)
            summary += [''] + focus_lines
        (run / f'{load_id}.summary.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
        tree = header + ['\nGrouped module -> Function -> device hierarchy:']
        for view in self.views:
            if view.name == 'detail':
                tree += [f'\nDetail: {self.expand}']
                if not view.module_nodes:
                    tree.append('No executed module matched this path.')
            children = defaultdict(list)
            for row in view.rows.values():
                if row['kind'] != 'kernel' or kernels:
                    children[row['parent_id']].append(row)
            for values in children.values():
                values.sort(key=lambda row: row.get(field) if row.get(field) is not None else -1, reverse=True)

            def render(parent, prefix=''):
                values = children[parent]
                for index, row in enumerate(values):
                    last = index == len(values) - 1
                    tree.append(prefix + ('└── ' if last else '├── ') + row['name'] + '  ' + format_row(row, partial))
                    render(row['node_id'], prefix + ('    ' if last else '│   '))
            render('')
        (run / f'{load_id}.tree.txt').write_text('\n'.join(tree) + '\n', encoding='utf-8')
        with (run / f'{load_id}.hierarchy.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for view in self.views:
                writer.writerows(view.rows.values())
        print('\n'.join(header[:6]), flush=True)
        print('\n'.join(policy_lines), flush=True)
        print('\n'.join(category_table(categories[:top], partial)), flush=True)
        print('\n' + '\n'.join(category_table(categories[:top], partial, averages=True)), flush=True)
        for category in categories[:top]:
            print('\n' + '\n'.join(category_lines(category)), flush=True)
        if focus_lines:
            print('\n' + '\n'.join(focus_lines), flush=True)
        if partial:
            print('* Known partial durations only; see summary/tree for missing attribution.', flush=True)
        if self.expand:
            print(f'Detail for {self.expand} saved in {load_id}.tree.txt and hierarchy.csv', flush=True)
        return dict(coverage=coverage, accounting=accounting, categories=len(categories),
                    grouped_nodes=len(grouped.rows), expand=self.expand,
                    cpu_group_definition='per-thread/node interval union; Self excludes direct child modules or CPU events',
                    device_definition='unique correlated device activities; categories deduplicate each activity by module type')
