#!/usr/bin/env python3
"""Deterministic tests of interval math and explicit device correlation.

Fixtures are synthetic; they do not stand in for DCU measurements.
"""
import csv
from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from module_report import build_module_report, write_module_report
from profile_inference import ModuleScopes, write_device_events


LABELS = {'module::<root> [Model]': ('<root>', 'Model'),
          'module::attn [Attention]': ('attn', 'Attention'),
          'module::attn.qkv_proj [Linear]': ('attn.qkv_proj', 'Linear')}


def event(name, start, end, parent=None, correlation=1, device='CPU'):
    result = NS(name=name, key=name, id=correlation, device_type='DeviceType.' + device,
                is_async=False, thread=1, node_id=-1, cpu_parent=parent, cpu_children=[],
                scope=7 if name in LABELS else 0,
                time_range=NS(start=start, end=end, elapsed_us=lambda: end-start))
    if parent is not None:
        parent.cpu_children.append(result)
    return result


def raw(link, duration, correlation=1, name='kernel', start=1000000):
    # Deliberately outside CPU scope intervals: ownership must use correlation.
    return NS(device_type=lambda: 'DeviceType.CUDA', linked_correlation_id=lambda: link,
              correlation_id=lambda: correlation, duration_ns=lambda: duration*1000,
              start_ns=lambda: start, device_index=lambda: 0,
              device_resource_id=lambda: 0, name=lambda: name)


def fixture():
    root = event('module::<root> [Model]', 0, 100, correlation=1)
    attn = event('module::attn [Attention]', 10, 70, root, 2)
    qkv = event('module::attn.qkv_proj [Linear]', 20, 40, attn, 3)
    mm = event('aten::mm', 22, 30, qkv, 4)
    bmm = event('aten::bmm', 50, 60, attn, 5)
    add = event('aten::add', 80, 90, root, 6)
    return [root, attn, qkv, mm, bmm, add], [raw(4, 7, 11), raw(5, 5, 12), raw(6, 3, 13)]


class ModuleReportChecks(unittest.TestCase):
    def build(self, events=None, devices=None, requested=True):
        base, kernels = fixture()
        modules, ops, metadata = build_module_report(
            base if events is None else events, LABELS,
            kernels if devices is None else devices, requested)
        return {r['module_path']: r for r in modules}, {(r['module_path'], r['operator_name']): r for r in ops}, metadata

    def test_nested_module_cpu_and_device_total_self(self):
        modules, ops, metadata = self.build()
        for path, cpu_total, cpu_self, dcu_total, dcu_self in (
            ('<root>', 100, 40, 15, 3), ('attn', 60, 40, 12, 5), ('attn.qkv_proj', 20, 20, 7, 7)):
            row = modules[path]
            self.assertEqual((row['cpu_total_us'], row['cpu_self_us']), (cpu_total, cpu_self))
            self.assertEqual((row['dcu_total_us'], row['dcu_self_us']), (dcu_total, dcu_self))
        self.assertEqual(ops['attn.qkv_proj', 'aten::mm']['dcu_self_us'], 7)
        self.assertNotIn(('attn', 'aten::mm'), ops)
        self.assertEqual(metadata['dcu_status'], 'correlated')
        self.assertEqual(sum(r['dcu_self_us'] for r in modules.values()), 15)

    def test_repeated_module_calls_accumulate(self):
        events, devices = fixture()
        second, second_devices = fixture()
        for e in second:
            e.id += 100
        devices += [raw(104, 7, 111), raw(105, 5, 112), raw(106, 3, 113)]
        modules, _, _ = self.build(events + second, devices)
        self.assertEqual(modules['attn']['calls'], 2)
        self.assertEqual(modules['attn']['cpu_total_us'], 120)
        self.assertEqual(modules['attn']['cpu_self_us'], 80)
        self.assertEqual(modules['attn']['dcu_total_us'], 24)
        self.assertEqual(modules['attn']['dcu_self_us'], 10)
        self.assertEqual(modules['<root>']['cpu_total_pct'], 200)  # overlapping root invocations, union denominator

    def test_overlapping_child_intervals_subtracted_once(self):
        events, devices = fixture()
        extra = event('module::attn.qkv_proj [Linear]', 30, 50, events[1], 7)
        modules, _, _ = self.build(events + [extra], devices)
        self.assertEqual(modules['attn']['cpu_self_us'], 30)

    def test_duplicate_device_record_is_not_counted_twice(self):
        events, devices = fixture()
        modules, _, metadata = self.build(events, devices + [devices[0]])
        self.assertEqual(modules['attn.qkv_proj']['dcu_self_us'], 7)
        self.assertEqual(metadata['event_counts']['duplicate_device_records'], 1)
        self.assertEqual(metadata['event_counts']['unique_device_events'], 3)

    def test_same_correlation_id_different_device_activity_is_preserved(self):
        events, devices = fixture()
        modules, _, metadata = self.build(events, devices + [raw(4, 2, 11, start=2000000)])
        self.assertEqual(modules['attn.qkv_proj']['dcu_self_us'], 9)
        self.assertEqual(metadata['event_counts']['unique_device_events'], 4)

    def test_gpu_module_annotations_are_excluded(self):
        events, devices = fixture()
        devices += [raw(0, 999, 3, name='module::attn.qkv_proj [Linear]')]
        modules, _, metadata = self.build(events, devices)
        self.assertEqual(modules['<root>']['dcu_total_us'], 15)
        self.assertEqual(metadata['event_counts']['excluded_device_annotations'], 1)
        self.assertEqual(metadata['dcu_status'], 'correlated')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'device.csv'
            gpu_annotation = event('module::attn.qkv_proj [Linear]', 0, 999, device='CUDA')
            stats = write_device_events(path, [gpu_annotation], LABELS)
            self.assertEqual(stats['device_activity_count'], 0)

    def test_cpu_only_fields_and_csv_are_blank(self):
        modules, ops, metadata = self.build(requested=False)
        self.assertEqual(metadata['dcu_status'], 'not_requested')
        self.assertIsNone(modules['attn']['dcu_total_us'])
        self.assertIsNone(ops['attn', 'aten::bmm']['dcu_self_us'])
        events, _ = fixture()
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            run = Path(directory)
            result = write_module_report(run, 'fixture', events, LABELS, None, False, 'dcu_self', 1)
            with (run / 'fixture.modules.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]['dcu_self_us'], '')
            self.assertEqual(result['effective_sort'], 'cpu_self_us')
            self.assertTrue((run / 'fixture.module_ops.csv').exists())

    def test_no_raw_kineto_link_information_is_unavailable(self):
        events, _ = fixture()
        modules, _, metadata = build_module_report(events, LABELS, None)
        self.assertEqual(metadata['dcu_status'], 'unavailable')
        self.assertTrue(all(row['dcu_total_us'] is None for row in modules))

    def test_unlinked_device_is_partial_and_percentages_blank(self):
        events, devices = fixture()
        modules, _, metadata = self.build(events, devices + [raw(999, 100, 14)])
        self.assertEqual(metadata['dcu_status'], 'partial')
        self.assertIsNone(modules['attn']['dcu_self_pct'])
        self.assertEqual(modules['attn']['dcu_self_us'], 5)
        self.assertEqual(metadata['event_counts']['missing_cpu_links'], 1)

    def test_ambiguous_cpu_correlation_is_not_guessed(self):
        events, devices = fixture()
        duplicate = event('aten::other', 23, 29, events[2], 4)
        modules, _, metadata = self.build(events + [duplicate], devices)
        self.assertEqual(metadata['event_counts']['ambiguous_cpu_links'], 1)
        self.assertIsNone(modules['attn.qkv_proj']['dcu_total_us'])
        self.assertEqual(modules['attn']['dcu_total_us'], 5)

    def test_missing_raw_fields_is_unavailable(self):
        modules, _, metadata = self.build(devices=[NS(device_type=lambda: 'DeviceType.CUDA', name=lambda: 'kernel')])
        self.assertEqual(metadata['dcu_status'], 'unavailable')
        self.assertEqual(metadata['event_counts']['missing_link_fields'], 1)
        self.assertIsNone(modules['attn']['dcu_total_us'])

    def test_operator_device_total_nests_but_self_is_unique(self):
        events, devices = fixture()
        outer = event('aten::outer', 21, 39, events[2], 7)
        inner = events[3]
        events[2].cpu_children.remove(inner)
        inner.cpu_parent = outer
        outer.cpu_children.append(inner)
        modules, ops, _ = self.build(events + [outer], devices)
        self.assertEqual(ops['attn.qkv_proj', 'aten::outer']['dcu_total_us'], 7)
        self.assertEqual(ops['attn.qkv_proj', 'aten::outer']['dcu_self_us'], 0)
        self.assertEqual(ops['attn.qkv_proj', 'aten::mm']['dcu_self_us'], 7)
        self.assertEqual(modules['attn.qkv_proj']['dcu_self_us'], 7)
        self.assertEqual(ops['attn.qkv_proj', 'aten::outer']['cpu_self_us'], 10)

    def test_percentages_use_root_union_and_unique_device_sum(self):
        modules, _, metadata = self.build()
        self.assertEqual(metadata['cpu_pct_denominator_us'], 100)
        self.assertEqual(metadata['dcu_pct_denominator_us'], 15)
        self.assertEqual(modules['attn']['cpu_total_pct'], 60)
        self.assertAlmostEqual(modules['attn']['dcu_self_pct'], 100/3)
        self.assertGreater(sum(row['cpu_total_pct'] for row in modules.values()), 100)

    def test_linked_device_outside_model_is_not_assigned_to_model(self):
        events, devices = fixture()
        events.append(event('aten::argmax', 1, 99, correlation=100))
        modules, _, metadata = self.build(events, devices + [raw(100, 10, 14)])
        self.assertEqual(modules['<root>']['dcu_total_us'], 15)
        self.assertEqual(metadata['dcu_pct_denominator_us'], 25)
        self.assertEqual(metadata['event_counts']['outside_module_events'], 1)
        self.assertEqual(metadata['dcu_status'], 'correlated')

    def test_missing_cpu_tree_keeps_scope_total_only(self):
        events, devices = fixture()
        for e in events:
            del e.cpu_parent
        modules, _, metadata = self.build(events, devices)
        self.assertEqual(modules['attn']['cpu_total_us'], 60)
        self.assertIsNone(modules['attn']['cpu_self_us'])
        self.assertIsNone(modules['attn']['cpu_total_pct'])
        self.assertEqual(metadata['dcu_status'], 'unavailable')

    def test_no_scopes_produces_explicit_empty_report(self):
        modules, ops, metadata = build_module_report([], LABELS, [])
        self.assertEqual(modules, [])
        self.assertEqual(ops, [])
        self.assertEqual(metadata['module_invocations'], 0)
        self.assertEqual(metadata['dcu_status'], 'unavailable')


class HookChecks(unittest.TestCase):
    def test_hook_registration_cleanup_on_success_and_forward_error(self):
        # Simulate nn.Module dispatch, including its always_call exception behavior.
        class Module:
            def __init__(self):
                self.before = []
                self.after = []

            def named_modules(self):
                yield '', self

            def register_forward_pre_hook(self, hook):
                self.before.append(hook)
                return NS(remove=lambda: self.before.remove(hook))

            def register_forward_hook(self, hook, always_call=False):
                self.assert_always = always_call
                self.after.append(hook)
                return NS(remove=lambda: self.after.remove(hook))

            def forward(self, fail):
                for hook in self.before:
                    hook(self, ())
                try:
                    if fail:
                        raise ValueError('forward error')
                finally:
                    for hook in self.after:
                        hook(self, (), None)
        for fail in (False, True):
            model = Module()
            scopes = ModuleScopes(model, NS(nn=NS(Module=Module)), lambda _: nullcontext())
            try:
                if fail:
                    with self.assertRaisesRegex(ValueError, 'forward error'):
                        model.forward(fail)
                else:
                    model.forward(fail)
                self.assertFalse(scopes.active)
                self.assertTrue(model.assert_always)
            finally:
                scopes.close()
            self.assertEqual((model.before, model.after, scopes.handles), ([], [], []))


if __name__ == '__main__':
    unittest.main()
