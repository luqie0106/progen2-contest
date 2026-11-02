#!/usr/bin/env python3
"""CPU-only checks of window boundaries, trace accounting and fail-stop sequencing."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import decode_profile_current as worker
import run_decode_profile_current as runner
import run_graph_dataflow as screen


class FakeEvent:
    def __init__(self, **kw):
        pass
    def record(self):
        pass
    def synchronize(self):
        pass
    def elapsed_time(self, other):
        return 2.0


class FakeCuda:
    Event = FakeEvent
    def synchronize(self):
        pass


class FakeTorch:
    cuda = FakeCuda()


class FakeGraph:
    def __init__(self):
        self.calls = 0
    def replay(self):
        self.calls += 1


class Checks(unittest.TestCase):
    def test_real_replay_count_and_window(self):
        with tempfile.TemporaryDirectory() as d:
            for mode in ('continuous', 'single'):
                graph = FakeGraph()
                observer = worker.ReplayObserver(graph, FakeTorch(), mode, 3, 4, Path(d))
                for _ in range(10):
                    observer.replay()
                self.assertEqual(graph.calls, 10)
                self.assertEqual(len(observer.host), 4)
                self.assertEqual(len(observer.pairs), 4 if mode == 'single' else 0)
                self.assertEqual(observer.result['device_mean_step_ms'], 0.5)

    def test_trace_types_overlap_and_unresolved_matrix(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'decode.trace.json'
            events = [dict(ph='X', cat=cat, name=name, ts=ts, dur=dur) for cat, name, ts, dur in (
                ('kernel', 'gemm', 0, 10), ('kernel', 'softmax', 5, 10),
                ('gpu_memcpy', 'copy', 20, 5), ('user_annotation', 'module::fake', 0, 90),
                ('hip_runtime', 'hipGraphLaunch', 0, 2))]
            for e in events:
                e['args'] = {'correlation': 7}
            events.append(dict(ph='X', cat='kernel', name='observer', ts=50, dur=20, args={'correlation': 8}))
            p.write_text(json.dumps(dict(traceEvents=events)))
            r = worker.summarize_trace(p, 2)
            self.assertEqual(r['device_activity_count'], 3)
            self.assertEqual(r['excluded_non_graph_or_ambiguous_activities'], 1)
            self.assertEqual(r['device_interval_union_us'], 20)
            self.assertEqual(sum(r['category_cumulative_us'].values()), 25)
            self.assertEqual(r['category_cumulative_us']['matrix_compute_unresolved_linear_vs_attention'], 10)
            p.write_text(json.dumps(dict(traceEvents=events[3:])))
            self.assertEqual(worker.summarize_trace(p, 2)['device_status'], 'unavailable_graph_internal_kernels')

    def test_combination_only_reuses_benchmark_without_gate_or_abba(self):
        calls = []
        def run(cmd, **kw):
            calls.append(cmd)
            folder = Path(cmd[cmd.index('--out')+1])/'benchmark'/'this-run'
            folder.mkdir(parents=True)
            (folder/'result.json').write_text(json.dumps(dict(status='completed', loads=[
                dict(load_id=str(i), runs=[dict(time_s=1.0)]) for i in range(4)])))
            return type('Process', (), {'returncode': 0})()
        with tempfile.TemporaryDirectory() as d, patch.object(screen.subprocess, 'run', side_effect=run):
            out = Path(d)/'combination'
            screen.main(out, premerge=True, combination_only=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][calls[0].index('--mode')+1], 'screen')
            self.assertEqual(calls[0][calls[0].index('--side')+1], 'B')
            self.assertEqual(json.loads((out/'review.json').read_text())['decision'], 'COMBINATION_PASS')

    def test_failed_combination_never_starts_measurement_and_archives(self):
        class Process:
            returncode = 1
        def git_result(cmd, **kw):
            args = cmd[1:]
            if args[0] == 'status' or args[0] == 'diff':
                return ''
            return 'test-sha'
        calls = []
        def run(cmd, **kw):
            calls.append(cmd)
            if cmd[0] == 'git':
                return None
            return Process()
        with tempfile.TemporaryDirectory() as d, patch.dict(runner.os.environ, {'DECODE_PROFILE_NATIVE_SO': __file__}), patch.object(runner.subprocess, 'check_output', side_effect=git_result), patch.object(runner.subprocess, 'run', side_effect=run):
            out = Path(d)/'result'
            with self.assertRaises(RuntimeError):
                runner.main(out)
            self.assertEqual(len([c for c in calls if c[0] != 'git']), 1)
            self.assertTrue(Path(str(out)+'.tar').exists())
            self.assertEqual(out.stat().st_mode & 0o777, 0o777)
            self.assertEqual((out/'summary.json').stat().st_mode & 0o777, 0o777)
            self.assertEqual(Path(str(out)+'.tar').stat().st_mode & 0o777, 0o777)
            self.assertEqual(json.loads((out/'summary.json').read_text())['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
