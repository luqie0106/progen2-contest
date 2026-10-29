#!/usr/bin/env python3
"""CPU/mock checks only: counter math, capture cleanup, and model-window orchestration."""
import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import collect_memory_traffic as collector
from memory_traffic import CaptureGate, configuration, counter_names, summarize_csv, traffic_bytes
from check_compile_recording import FakeSession
from run_memory_traffic import summarize_run


def row(kind):
    return dict({name: '0' for name in counter_names(kind)}, Index='0', KernelName='fixture',
                **{'gpu-id': '8', 'BeginNs': '100', 'EndNs': '150'})


class FakeGate:
    capture = CaptureGate.capture

    def __init__(self):
        self.switches = []
        self.enabled = None

    def switch(self, enabled):
        self.enabled = enabled
        self.switches.append(dict(enabled=enabled, status=0))


class TrafficChecks(unittest.TestCase):
    def test_raw_all_instances_recover_128_mib_write(self):
        sample = row('write')
        for i in range(32):
            sample[f'TCC_EA_WRREQ[{i}]'] = '65536'
            sample[f'TCC_EA_WRREQ_64B[{i}]'] = '65536'
        self.assertEqual(traffic_bytes(sample, 'write'), 128 * 1024**2)

    def test_both_interfaces_and_32_64_byte_requests(self):
        sample = row('read')
        for name, value in {'TCC_EA_RDREQ[0]': 5, 'TCC_EA_RDREQ_32B[0]': 2,
                            'TCC_EA_RDREQ[16]': 3, 'TCC_EA_RDREQ_32B[16]': 1,
                            'TCC_EA1_RDREQ[31]': 1, 'TCC_EA1_RDREQ_32B[31]': 1}.items():
            sample[name] = str(value)
        self.assertEqual(traffic_bytes(sample, 'read'), 448)
        sample = row('write')
        for name, value in {'TCC_EA_WRREQ[0]': 5, 'TCC_EA_WRREQ_64B[0]': 2,
                            'TCC_EA_WRREQ[16]': 3, 'TCC_EA_WRREQ_64B[16]': 1,
                            'TCC_EA1_WRREQ[31]': 1}.items():
            sample[name] = str(value)
        self.assertEqual(traffic_bytes(sample, 'write'), 384)

    def test_bad_counts_and_missing_instances_fail(self):
        for value in ('', '-1', 'NaN', 'Infinity', '0.5'):
            sample = row('read')
            sample['TCC_EA_RDREQ[0]'] = value
            with self.assertRaises((ValueError, ArithmeticError)):
                traffic_bytes(sample, 'read')
        sample = row('read')
        del sample['TCC_EA_RDREQ[31]']
        with self.assertRaises(KeyError):
            traffic_bytes(sample, 'read')
        sample = row('read')
        sample['TCC_EA_RDREQ_32B[0]'] = '1'
        with self.assertRaises(ValueError):
            traffic_bytes(sample, 'read')

    def test_relation_anomaly_is_explicit_partial_not_a_clamped_total(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.csv'
            valid = row('write')
            valid['TCC_EA_WRREQ[0]'] = '2'
            invalid = dict(valid, Index='1')
            invalid['TCC_EA_WRREQ_64B[0]'] = '6'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(valid))
                writer.writeheader()
                writer.writerows([valid, invalid])
            report = summarize_csv(path, 'write')
            self.assertEqual(report['status'], 'partial')
            self.assertIsNone(report['bytes'])
            self.assertEqual(report['known_bytes'], 64)
            self.assertEqual(report['valid_dispatch_fraction'], .5)
            self.assertEqual(report['invalid_kernel_dispatches'], 1)
            self.assertEqual(report['invalid_dispatches'][0]['raw_counters']['TCC_EA_WRREQ_64B[0]'], '6')
            self.assertIsNone(report['kernels'][0]['bytes'])
            self.assertEqual(report['kernels'][0]['calls'], 2)

    def test_csv_grouping_rejects_empty_partial_and_duplicate_capture(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'raw.csv'
            sample = row('read')
            sample['TCC_EA_RDREQ[31]'] = '2'
            def write(rows, columns=None):
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns or list(sample), extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(rows)
            write([sample])
            report = summarize_csv(path, 'read')
            self.assertEqual(report['bytes'], 128)
            self.assertEqual(report['gpu_id'], '8')
            self.assertEqual(report['kernels'][0]['counter_duration_ns'], 50)
            write([])
            with self.assertRaises(ValueError):
                summarize_csv(path, 'read')
            write([sample, sample])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                summarize_csv(path, 'read')
            write([sample], [key for key in sample if key != 'TCC_EA_RDREQ[31]'])
            with self.assertRaisesRegex(ValueError, 'Missing'):
                summarize_csv(path, 'read')

    def test_gate_synchronizes_before_start_and_before_stop_even_on_error(self):
        gate = FakeGate()
        states = []
        with self.assertRaisesRegex(RuntimeError, 'generate'):
            with gate.capture(lambda: states.append(gate.enabled)):
                raise RuntimeError('generate')
        self.assertEqual(states, [None, True])
        self.assertFalse(gate.enabled)
        # A failing device sync must still attempt to disable capture.
        gate = FakeGate()
        def synchronize():
            if gate.enabled:
                raise RuntimeError('sync')
        with self.assertRaisesRegex(RuntimeError, 'sync'):
            with gate.capture(synchronize):
                pass
        self.assertFalse(gate.enabled)

    def test_model_load_and_warmups_excluded_and_output_validated(self):
        for fail_generate in (False, True):
            gate = FakeGate()
            session = FakeSession()
            calls = []
            class Solution:
                metadata = {'precision': 'fp32'}
                compile_session = session
                def reset(self):
                    self.assert_disabled = not gate.enabled
                def generate(self, prefixes, tokens):
                    calls.append(gate.enabled)
                    if gate.enabled and fail_generate:
                        raise RuntimeError('generation failed')
                    return ['A' * tokens]
            solution = Solution()
            def load_solution(*args):
                self.assertFalse(gate.enabled)
                return solution
            contest = SimpleNamespace(configure_runtime=lambda: None, load_solution=load_solution,
                                      validate_prefixes=lambda *a: None,
                                      validate_outputs=lambda outputs, *a: outputs)
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, init=lambda: None,
                                    synchronize=lambda: None, get_device_properties=lambda _: SimpleNamespace(gcnArchName='gfx936:x')),
                                    version=SimpleNamespace(hip='fixture'))
            modules = {'torch': torch, 'tokenizers': SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: None)),
                       'torch_compile.core': SimpleNamespace(environment=lambda: {'git_commit': 'fixture'})}
            with TemporaryDirectory() as folder:
                root = Path(folder)
                (root / 'public_test_data').mkdir()
                (root / 'public_test_data/public_cases.json').write_text(json.dumps({'loads': [dict(
                    id='fixture', batch_size=1, prefix_tokens=1, new_tokens=4,
                    prefixes=['A'], reference_outputs=['AAAA'])]}))
                args = SimpleNamespace(output=root / 'result.json', group='combined',
                                       load='fixture', tokens=2, warmup=3)
                with patch.object(collector, 'ROOT', root), patch.object(collector, 'contest', contest), \
                        patch.object(collector, 'CaptureGate', return_value=gate), \
                        patch.dict(sys.modules, modules), patch.dict('os.environ'), contextlib.redirect_stdout(io.StringIO()):
                    if fail_generate:
                        with self.assertRaisesRegex(RuntimeError, 'generation failed'):
                            collector.collect(args)
                    else:
                        collector.collect(args)
                data = json.loads(args.output.read_text())
                self.assertEqual(calls, [False, False, False, True])
                self.assertFalse(gate.enabled)
                self.assertEqual(data['status'], 'failed' if fail_generate else 'completed')
                if not fail_generate:
                    self.assertEqual(data['same'], data['total'])
                    self.assertEqual(data['call']['new_backend_invocations'], 0)

    def test_four_factor_settings(self):
        self.assertEqual(configuration('baseline')['submission'], 'baseline')
        for group in ('sdpa', 'compile', 'combined'):
            self.assertEqual(configuration(group)['submission'], 'sdpa_compile')
        self.assertEqual(configuration('sdpa')['compile_scope'], 'original')
        self.assertEqual(configuration('compile')['attention_backend'], 'original')
        self.assertEqual(configuration('combined')['compile_scope'], 'compile-mlp')

    def test_saved_four_group_report_and_wrong_model_rejection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            groups = ['baseline', 'sdpa', 'compile', 'combined']
            (root / 'configuration.json').write_text(json.dumps(dict(
                groups=groups, loads=['fixture'], tokens=8, warmup=3)))
            (root / 'commit.txt').write_text('fixture')
            for group in groups:
                config = configuration(group)
                meta = dict(precision='fp32', team_name='starter_fp32_baseline')
                if group != 'baseline':
                    meta.update(attention_backend=config['attention_backend'], qkv_layout='native',
                                compile_settings=dict(scope=config['compile_scope'], mode='default', dynamic='auto'),
                                compiled_targets=['mlp.forward'] * (27 if group in ('compile', 'combined') else 0),
                                patched_attention_modules=27 if group in ('sdpa', 'combined') else 0)
                for kind in ('read', 'write'):
                    directory = root / f'{group}-fixture-{kind}'
                    directory.mkdir()
                    sample = row(kind)
                    sample[counter_names(kind)[0]] = '10'
                    with (directory / 'counters.csv').open('w', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(sample))
                        writer.writeheader()
                        writer.writerow(sample)
                    (directory / 'result.json').write_text(json.dumps(dict(
                        status='completed', group=group, configuration=config, load_id='fixture',
                        tokens=8, warmup=3, environment={'git_commit': 'fixture'}, same=8, total=8,
                        consistency_rate=1.0, solution_metadata=meta,
                        capture_switches=[dict(enabled=flag, status=0) for flag in (False, True, False)],
                        call=dict(available=group != 'baseline', new_backend_invocations=0))))
            with contextlib.redirect_stdout(io.StringIO()):
                records = summarize_run(root)
            self.assertEqual(len(records), 8)
            self.assertTrue((root / 'combined-fixture-read/kernels.csv').exists())
            path = root / 'combined-fixture-read/result.json'
            data = json.loads(path.read_text())
            data['solution_metadata']['attention_backend'] = 'original'
            path.write_text(json.dumps(data))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'Wrong model'):
                summarize_run(root)


if __name__ == '__main__':
    unittest.main()
