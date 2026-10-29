#!/usr/bin/env python3
"""Mock the real Benchmark entry point to verify compile-record integration."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / 'tools/benchmark_inference.py'
CASES_PATH = ROOT / 'public_test_data/public_cases.json'


class TimerProbe:
    """Alternating fake perf_counter boundaries and track timer state."""
    def __init__(self):
        self.inside = False
        self.value = 10.0
        self.events = []

    def perf_counter(self):
        if self.inside:
            self.value += 0.5
            self.inside = False
            self.events.append(('timer_end', self.value))
        else:
            self.inside = True
            self.events.append(('timer_start', self.value))
        return self.value


class FakeSession:
    def __init__(self, timer, enforce_outside=True):
        self.timer = timer
        self.enforce_outside = enforce_outside
        self.events = []
        self.call_context = None
        self.graph_breaks = 0
        self.compiler_entrypoints = 2
        self.saved_snapshots = []

    def observation(self):
        if self.enforce_outside and self.timer.inside:
            raise AssertionError('session.observation ran inside the benchmark timer')
        self.timer.events.append(('observation', self.call_context))
        return {'backend_invocations': len(self.events),
                'graph_breaks': self.graph_breaks,
                'compiler_entrypoints': self.compiler_entrypoints}

    def add_backend_event(self, recompile, duration_s):
        self.events.append({'context': dict(self.call_context),
                            'is_recompile': recompile,
                            'duration_s': duration_s})
        self.graph_breaks += 1

    def save(self):
        if self.enforce_outside and self.timer.inside:
            raise AssertionError('session.save ran inside the benchmark timer')
        self.timer.events.append(('save', self.call_context))
        self.saved_snapshots.append(len(self.events))


class FakeSolution:
    def __init__(self, session, timer, outputs, fail_call=None):
        self.compile_session = session
        self.timer = timer
        self.outputs = outputs
        self.fail_call = fail_call
        self.calls = 0

    def reset(self):
        pass

    def generate(self, prefixes, max_new_tokens):
        self.calls += 1
        if self.compile_session is not None:
            # CompileRecorder has attached the phase before timing starts.
            context = self.compile_session.call_context
            if context is None:
                raise AssertionError('call context missing during generate')
            if self.calls == 1:
                self.compile_session.add_backend_event(True, 0.3)
            elif self.calls == 2:
                self.compile_session.add_backend_event(True, 0.5)
        if self.calls == self.fail_call:
            raise RuntimeError('mock generate failure')
        return list(self.outputs)


class FakeContest:
    def __init__(self, solution):
        self.solution = solution
        self.synchronizations = 0

    def configure_runtime(self):
        pass

    def load_solution(self, *args):
        return self.solution

    def synchronize(self, device, torch):
        self.synchronizations += 1

    @staticmethod
    def validate_prefixes(tokenizer, prefixes, batch, length):
        assert len(prefixes) == batch

    @staticmethod
    def validate_outputs(outputs, batch, length):
        assert len(outputs) == batch
        assert all(len(output) == length for output in outputs)
        return outputs


def load_benchmark_module():
    name = '_compile_benchmark_integration_under_test'
    spec = importlib.util.spec_from_file_location(name, BENCHMARK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        # The benchmark object keeps its globals, while later tests may import
        # or load another copy without inheriting this test's module entry.
        sys.modules.pop(name, None)
    return module


class CompileBenchmarkIntegrationChecks(unittest.TestCase):
    def run_benchmark(self, *, has_session=True, fail_call=None, warmup=1, repeat=2):
        benchmark = load_benchmark_module()
        timer = TimerProbe()
        session = FakeSession(timer, enforce_outside=fail_call is None) if has_session else None
        cases = json.loads(CASES_PATH.read_text())['loads']
        load = next(load for load in cases if load['id'] == 'load1_b1_l32_g256')
        solution = FakeSolution(session, timer, load['reference_outputs'], fail_call)
        contest = FakeContest(solution)
        tensor_device = types.SimpleNamespace(type='cuda')
        fake_torch = types.SimpleNamespace(
            __version__='fake-torch',
            device=lambda value: tensor_device,
            cuda=types.SimpleNamespace(is_available=lambda: True,
                                       get_device_name=lambda device: 'fake-HIP'),
            version=types.SimpleNamespace(hip='fake-HIP'),
        )
        tokenizer_type = type('FakeTokenizer', (), {
            'from_file': staticmethod(lambda path: object()),
        })
        output_parent = tempfile.TemporaryDirectory(prefix='compile-benchmark-check-')
        self.addCleanup(output_parent.cleanup)
        argv = ['benchmark_inference.py', '--submission', str(ROOT / 'torch_compile'),
                '--device', 'cuda:0', '--warmup', str(warmup), '--repeat', str(repeat),
                '--load', 'load1_b1_l32_g256', '--output-root', output_parent.name]
        contexts = [
            patch.object(benchmark, 'contest', contest),
            patch.object(benchmark.time, 'perf_counter', timer.perf_counter),
            patch.object(sys, 'argv', argv),
            patch.dict(sys.modules, {'torch': fake_torch,
                                     'tokenizers': types.SimpleNamespace(Tokenizer=tokenizer_type)}),
        ]
        for context in contexts:
            context.start()
            self.addCleanup(context.stop)
        return benchmark, timer, session, solution, output_parent

    def result(self, output_parent):
        files = list(Path(output_parent.name).glob('*/result.json'))
        self.assertEqual(len(files), 1)
        return json.loads(files[0].read_text())

    def test_warmup_measured_and_reuse_events_have_distinct_rows(self):
        benchmark, timer, session, solution, output = self.run_benchmark()
        benchmark.main()
        result = self.result(output)
        row = result['loads'][0]
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(len(row['warmups']), 1)
        self.assertEqual(row['warmups'][0]['new_backend_invocations'], 1)
        self.assertEqual(row['warmups'][0]['phase'], 'warmup')
        self.assertEqual(row['runs'][0]['compile']['new_backend_invocations'], 1)
        self.assertEqual(row['runs'][0]['compile']['phase'], 'measured')
        self.assertEqual(row['runs'][1]['compile']['new_backend_invocations'], 0)
        self.assertTrue(row['runs'][1]['compile']['no_new_backend_invocations'])
        self.assertTrue(all(run['exact_match'] for run in row['runs']))
        self.assertEqual([e['context']['phase'] for e in session.events],
                         ['warmup', 'measured'])
        self.assertEqual(result['compile_recording']['calls'],
                         [row['warmups'][0], row['runs'][0]['compile'], row['runs'][1]['compile']])
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(solution.calls, 3)

        # Every observation/save event is outside each timer start/end pair.
        active = False
        for kind, _ in timer.events:
            if kind == 'timer_start':
                self.assertFalse(active)
                active = True
            elif kind == 'timer_end':
                self.assertTrue(active)
                active = False
            elif kind in ('observation', 'save'):
                self.assertFalse(active, kind)
        self.assertFalse(active)

    def test_baseline_without_session_uses_null_compile_fields(self):
        benchmark, timer, session, _, output = self.run_benchmark(has_session=False, repeat=1)
        benchmark.main()
        result = self.result(output)
        self.assertEqual(result['status'], 'completed')
        for call in result['loads'][0]['warmups'] + [r['compile'] for r in result['loads'][0]['runs']]:
            self.assertFalse(call['available'])
            self.assertIsNone(call['new_backend_invocations'])
            self.assertIsNone(call['backend_compile_s'])
            self.assertIsNone(call['no_new_backend_invocations'])
        self.assertFalse(result['compile_recording']['available'])
        self.assertFalse(timer.inside)

    def test_generate_exception_saves_pending_failure_record(self):
        benchmark, timer, session, _, output = self.run_benchmark(fail_call=2, repeat=1)
        with self.assertRaisesRegex(RuntimeError, 'mock generate failure'):
            benchmark.main()
        # A failed call never reaches the existing end-timer sample, so it has
        # no measured duration. Clear the fake clock after the exception.
        timer.inside = False
        result = self.result(output)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['error'], 'RuntimeError: mock generate failure')
        self.assertEqual(session.call_context, None)
        calls = result['compile_recording']['calls']
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]['phase'], 'warmup')
        self.assertEqual(calls[1]['phase'], 'measured')
        self.assertEqual(calls[1]['error'], 'RuntimeError: mock generate failure')
        self.assertEqual(calls[1]['new_backend_invocations'], 1)
        self.assertIsNone(calls[1]['elapsed_s'])
        self.assertFalse(timer.inside)


if __name__ == '__main__':
    unittest.main()
