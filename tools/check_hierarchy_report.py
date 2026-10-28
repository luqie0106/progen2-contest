#!/usr/bin/env python3
"""Synthetic hierarchy and accounting tests; never substitutes for DCU validation."""
import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace as NS

from check_module_report import event, raw
from module_report import build_module_report, write_module_report
from hierarchy_report import Hierarchy, category_table, direct_ops_by_type, direct_ops_by_node


def layers(count=27):
    labels = {}
    events = []
    devices = []

    def module(path, kind, start, end, parent):
        label = f'module::{path} [{kind}]'
        labels[label] = (path, kind)
        result = event(label, start, end, parent, len(events) + 1)
        result.scope = 7
        events.append(result)
        return result

    def op(name, start, end, parent):
        result = event(name, start, end, parent, len(events) + 1)
        events.append(result)
        return result

    root = module('<root>', 'ProGenForCausalLM', 0, count*100+100, None)
    for index in range(count):
        t = index*100
        path = f'transformer.h.{index}'
        block = module(path, 'ProGenBlock', t+1, t+100, root)
        attn = module(path+'.attn', 'ProGenAttention', t+5, t+65, block)
        qkv = module(path+'.attn.qkv_proj', 'Linear', t+10, t+30, attn)
        linear = op('aten::linear', t+11, t+29, qkv)
        mm = op('aten::mm', t+12, t+28, linear)
        bmm = op('aten::bmm', t+40, t+50, attn)
        mlp = module(path+'.mlp', 'ProGenMLP', t+70, t+95, block)
        fc = module(path+'.mlp.fc_in', 'Linear', t+75, t+90, mlp)
        fc_mm = op('aten::addmm', t+76, t+89, fc)
        for operator, duration in ((mm, 2), (bmm, 5), (fc_mm, 3)):
            devices.append(raw(operator.id, duration, len(devices)+10000,
                               name='compiler_kernel_' + operator.name + '_long_name'))
    return events, labels, devices


class HierarchyChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.events, self.labels, self.devices = layers()

    def report(self, expand=None, kernels=False, requested=True, devices=None):
        out = io.StringIO()
        with redirect_stdout(out):
            result = write_module_report(self.run, 'fixture', self.events, self.labels,
                                         self.devices if devices is None else devices,
                                         requested, 'dcu_self', 30, expand, kernels)
        with (self.run / 'fixture.hierarchy.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        return result, rows, out.getvalue()

    def test_27_layers_group_into_categories_and_module_tree(self):
        result, rows, terminal = self.report()
        self.assertNotIn('transformer.h.26', terminal)
        self.assertLess(terminal.count('ProGenAttention'), 10)  # grouped tables/components, never 27 layers
        attention = [row for row in rows if row['view'] == 'grouped' and
                     row['kind'] == 'module' and row['module_type'] == 'ProGenAttention']
        self.assertEqual(len(attention), 1)
        self.assertEqual(int(attention[0]['calls']), 27)
        self.assertEqual(float(attention[0]['dcu_total_us']), 189)
        self.assertEqual(float(attention[0]['dcu_self_us']), 135)
        self.assertEqual(float(attention[0]['dcu_total_avg_us']), 7)
        self.assertEqual(result['hierarchy']['accounting']['status'], 'pass')
        self.assertEqual(result['hierarchy']['accounting']['kernel_events'], 81)
        summary = (self.run / 'fixture.summary.txt').read_text()
        self.assertIn('Linear', summary)
        self.assertIn('CPU Total/Self', summary)

    def test_native_aten_nesting_and_full_kernel_names_in_csv_only(self):
        _, rows, terminal = self.report()
        by_id = {row['node_id']: row for row in rows}
        mm = next(row for row in rows if row['name'] == 'aten::mm')
        self.assertEqual(by_id[mm['parent_id']]['name'], 'aten::linear')
        kernels = [row for row in rows if row['kind'] == 'kernel']
        self.assertTrue(kernels)
        self.assertTrue(all(by_id[row['parent_id']]['kind'] == 'aten' for row in kernels))
        self.assertNotIn('compiler_kernel_', terminal)
        self.assertNotIn('compiler_kernel_', (self.run / 'fixture.tree.txt').read_text())
        self.assertEqual(float(mm['dcu_self_us']), 54)
        linear = by_id[mm['parent_id']]
        self.assertEqual(float(linear['dcu_total_us']), 54)
        self.assertEqual(float(linear['dcu_self_us']), 0)

    def test_selected_layer_detail_uses_native_subtree(self):
        result, rows, _ = self.report(expand='transformer.h.0.attn', kernels=True)
        detail = [row for row in rows if row['view'] == 'detail']
        self.assertTrue(detail)
        self.assertFalse(any('transformer.h.1.' in row['module_paths'] for row in detail))
        self.assertFalse(any('.mlp' in row['module_paths'] for row in detail))
        self.assertIn('compiler_kernel_', (self.run / 'fixture.tree.txt').read_text())
        self.assertEqual(sum(float(row['dcu_self_us']) for row in detail if row['kind'] == 'kernel'), 7)
        self.assertEqual(result['hierarchy']['accounting']['kernel_duration_us'], 270)

    def test_partial_coverage_unresolved_and_other_remain_visible(self):
        devices = self.devices + [raw(9999999, 11, 99999, name='unlinked_kernel')]
        result, rows, terminal = self.report(devices=devices)
        hierarchy = result['hierarchy']
        self.assertEqual(result['dcu_status'], 'partial')
        self.assertAlmostEqual(hierarchy['coverage']['cpu_link_event_rate'], 81/82)
        self.assertAlmostEqual(hierarchy['coverage']['module_duration_rate'], 270/281)
        self.assertIn('missing=1', terminal)
        self.assertIn('* Known partial', terminal)
        self.assertIn('Unattributed/Other', (self.run / 'fixture.tree.txt').read_text())
        self.assertEqual(hierarchy['accounting']['kernel_duration_us'], 281)
        self.assertEqual(hierarchy['accounting']['module_self_us'], 270)
        self.assertEqual(hierarchy['accounting']['status'], 'pass')  # Captured-event accounting, not complete attribution.
        unresolved = next(row for row in rows if row['name'] == 'unlinked_kernel')
        self.assertEqual(unresolved['kind'], 'kernel')
        self.assertIn('partial', unresolved['attribution_status'])

    def test_outside_model_link_is_separate_from_missing_link(self):
        outside = event('aten::argmax', 0, 10, correlation=9999)
        self.events.append(outside)
        result, rows, terminal = self.report(devices=self.devices + [raw(9999, 4, 99999)])
        self.assertEqual(result['dcu_status'], 'correlated')
        self.assertEqual(result['hierarchy']['coverage']['cpu_link_event_rate'], 1)
        self.assertAlmostEqual(result['hierarchy']['coverage']['module_event_rate'], 81/82)
        self.assertIn('outside-module=1', terminal)
        self.assertEqual(result['hierarchy']['accounting']['module_self_us'], 270)
        self.assertEqual(result['hierarchy']['accounting']['kernel_duration_us'], 274)

    def test_cpu_only_dcu_values_empty(self):
        result, rows, _ = self.report(requested=False)
        self.assertEqual(result['dcu_status'], 'not_requested')
        self.assertTrue(all(row['dcu_total_us'] == '' and row['dcu_self_us'] == '' for row in rows))
        self.assertFalse(any(row['kind'] == 'kernel' for row in rows))
        self.assertIsNone(result['hierarchy']['coverage']['module_event_rate'])
        self.assertEqual(result['hierarchy']['accounting']['status'], 'unavailable')

    def test_no_semantic_rope_kv_or_qk_vs_av_guess(self):
        _, rows, _ = self.report()
        names = {row['name'] for row in rows}
        self.assertIn('aten::bmm', names)
        self.assertFalse(any(name in names for name in ('RoPE', 'KV Cache', 'QK MatMul', 'Attention x V')))

    def test_duplicate_raw_event_not_recounted_in_hierarchy(self):
        result, _, _ = self.report(devices=self.devices + [self.devices[0]])
        self.assertEqual(result['event_counts']['duplicate_device_records'], 1)
        self.assertEqual(result['hierarchy']['accounting']['kernel_events'], 81)
        self.assertEqual(result['hierarchy']['accounting']['status'], 'pass')

    def test_category_totals_deduplicate_recursive_type(self):
        self.events = []
        self.labels = {}
        for path, start, stop in (('<root>', 0, 100), ('child', 10, 50)):
            name = f'module::{path} [Shared]'
            parent = self.events[0] if self.events else None
            self.labels[name] = (path, 'Shared')
            e = event(name, start, stop, parent, len(self.events)+1)
            e.scope = 7
            self.events.append(e)
        op = event('aten::mm', 20, 30, self.events[1], 3)
        self.events.append(op)
        self.devices = [raw(3, 7)]
        _, rows, _ = self.report()
        summary = (self.run / 'fixture.summary.txt').read_text()
        line = next(line for line in summary.splitlines() if line.startswith('Shared'))
        self.assertIn('100.00', line)
        self.assertNotIn('140.00', line)
        # Per-module inclusive totals still retain their valid nesting.
        modules = [row for row in rows if row['kind'] == 'module']
        self.assertEqual(sum(float(row['dcu_total_us']) for row in modules), 14)
        self.assertEqual(sum(float(row['dcu_self_us']) for row in modules), 7)

    def test_unknown_expand_path_is_explicit(self):
        _, _, _ = self.report(expand='does.not.exist')
        self.assertIn('No executed module matched this path.', (self.run / 'fixture.tree.txt').read_text())

    def test_missing_identity_fields_are_unknown_not_fabricated_kernels(self):
        unknown = NS(device_type=lambda: 'DeviceType.CUDA', name=lambda: 'unsupported_activity')
        result, rows, terminal = self.report(devices=self.devices + [unknown])
        self.assertIsNone(result['hierarchy']['coverage']['cpu_link_event_rate'])
        self.assertEqual(result['hierarchy']['accounting']['status'], 'partial')
        self.assertTrue(any(row['kind'] == 'unavailable' for row in rows))
        self.assertFalse(any(row['kind'] == 'kernel' and row['name'] == 'unsupported_activity' for row in rows))
        self.assertIn('missing-fields=1', terminal)

    def test_direct_module_device_link_keeps_other_bucket(self):
        result, rows, _ = self.report(devices=self.devices + [raw(self.events[0].id, 9, 99999)])
        accounting = result['hierarchy']['accounting']
        self.assertEqual(accounting['module_self_us'], 279)
        self.assertEqual(accounting['operator_self_us'], 270)
        self.assertEqual(accounting['module_duration_without_function_link_us'], 9)
        self.assertEqual(accounting['status'], 'pass')
        self.assertTrue(any(row['name'] == 'Unattributed/Other (no Function link)' for row in rows))

    def test_direct_attention_operators_exclude_projection_and_mlp_children(self):
        modules, ops, _ = build_module_report(self.events, self.labels, self.devices)
        grouped = direct_ops_by_type(modules, ops)
        attention = {row['name']: row for row in grouped['ProGenAttention']}
        self.assertEqual(set(attention), {'aten::bmm'})
        self.assertEqual(attention['aten::bmm']['calls'], 27)
        self.assertEqual(attention['aten::bmm']['cpu_self_us'], 270)
        self.assertEqual(attention['aten::bmm']['dcu_self_us'], 135)
        self.assertEqual(sum(row['dcu_self_us'] for row in grouped['Linear']), 135)
        self.assertNotIn('ProGenMLP', grouped)  # this fixture's work is in its child Linear

    def test_compact_tables_fit_80_columns_and_keep_partial_marker(self):
        row = dict(name='ProGenAttention', calls=216,
                   cpu_total_us=422758.70, cpu_self_us=361460.99,
                   dcu_total_us=43491.64, dcu_self_us=31016.77,
                   cpu_total_avg_us=1957.22, cpu_self_avg_us=1673.43,
                   dcu_total_avg_us=201.35, dcu_self_avg_us=143.60)
        for averages in (False, True):
            lines = category_table([row], True, averages=averages)
            self.assertTrue(all(len(line) <= 80 for line in lines))
            self.assertIn('CPU Total', lines[1])
            self.assertIn('DCU Self', lines[1])
            self.assertIn('*', lines[2])

    def test_direct_operator_cpu_only_keeps_dcu_unknown(self):
        modules, ops, _ = build_module_report(self.events, self.labels, None, device_requested=False)
        grouped = direct_ops_by_type(modules, ops)
        self.assertTrue(all(row['dcu_self_us'] is None for rows in grouped.values() for row in rows))

    def test_all_meaningful_types_and_actual_projection_roles_are_expanded(self):
        _, _, terminal = self.report()
        self.assertIn('Linear - operators by actual module role', terminal)
        self.assertIn('aten::mm', terminal)
        self.assertIn('aten::addmm', terminal)
        self.assertIn('ProGenMLP - actual child modules', terminal)
        self.assertIn('fc_in [Linear]', terminal)
        self.assertIn('qkv_proj [Linear]', terminal)

    def test_activation_type_has_its_own_operators(self):
        mlp = next(e for e in self.events if e.name == 'module::transformer.h.0.mlp [ProGenMLP]')
        name = 'module::transformer.h.0.mlp.act [NewGELUActivation]'
        self.labels[name] = ('transformer.h.0.mlp.act', 'NewGELUActivation')
        act = event(name, 90, 94, mlp, 50000)
        act.scope = 7
        tanh = event('aten::tanh', 91, 93, act, 50001)
        self.events += [act, tanh]
        self.devices += [raw(50001, 1, 50002)]
        result, _, terminal = self.report()
        self.assertIn('NewGELUActivation - Direct ATen operators', terminal)
        self.assertIn('aten::tanh', terminal)
        self.assertIn('act [NewGELUActivation]', terminal)
        self.assertEqual(result['hierarchy']['accounting']['status'], 'pass')

    def test_same_aten_name_stays_separate_for_qkv_and_mlp_linear_roles(self):
        for e in self.events:
            if e.name == 'aten::addmm':
                e.name = e.key = 'aten::mm'
        hierarchy = Hierarchy()
        _, _, metadata = build_module_report(self.events, self.labels, self.devices, hierarchy=hierarchy)
        grouped = hierarchy.views[0]
        grouped.finish(metadata['dcu_status'], True)
        operators = direct_ops_by_node(grouped)
        roles = {row['name']: operators[row['node_id']] for row in grouped.rows.values()
                 if row['kind'] == 'module' and row['module_type'] == 'Linear'}
        qkv = next(row for row in roles['qkv_proj [Linear]'] if row['name'] == 'aten::mm')
        fc = next(row for row in roles['fc_in [Linear]'] if row['name'] == 'aten::mm')
        self.assertEqual(qkv['dcu_self_us'], 54)
        self.assertEqual(fc['dcu_self_us'], 81)
        self.assertEqual(qkv['calls'], 27)
        self.assertEqual(fc['calls'], 27)


if __name__ == '__main__':
    unittest.main()
