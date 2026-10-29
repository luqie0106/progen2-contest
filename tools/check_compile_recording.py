#!/usr/bin/env python3
"""Standard-library tests for per-call compile attribution; no Torch/GPU needed."""
import unittest

from compile_recording import CompileRecorder


class FakeSession:
    def __init__(self):
        self.events = []
        self.call_context = None
        self.graph_breaks = 0
        self.compiler_entrypoints = 4
        self.save_count = 0
        self.save_error = None

    def observation(self):
        return {
            'backend_invocations': len(self.events),
            'graph_breaks': self.graph_breaks,
            'compiler_entrypoints': self.compiler_entrypoints,
        }

    def add_event(self, *, is_recompile=False, duration_s=0.25):
        self.events.append({
            'context': dict(self.call_context),
            'is_recompile': is_recompile,
            'duration_s': duration_s,
        })

    def save(self):
        self.save_count += 1
        if self.save_error is not None:
            raise self.save_error


class Solution:
    def __init__(self, session):
        if session is not None:
            self.compile_session = session


class CompileRecordingChecks(unittest.TestCase):
    def test_warmup_and_measured_calls_are_attributed_separately(self):
        session = FakeSession()
        recorder = CompileRecorder(Solution(session))

        warmup = recorder.begin('load1', 'warmup', 0)
        self.assertEqual(session.call_context, {'load_id': 'load1', 'phase': 'warmup', 'iteration': 0})
        session.add_event(is_recompile=True, duration_s=0.8)
        session.add_event(is_recompile=False, duration_s=0.2)
        warmup_row = recorder.finish(warmup, elapsed_s=1.25)

        measured = recorder.begin('load1', 'measured', 1)
        session.add_event(is_recompile=False, duration_s=0.1)
        session.graph_breaks += 2
        measured_row = recorder.finish(measured, elapsed_s=0.5)

        self.assertEqual(warmup_row['backend_event_range'], [0, 2])
        self.assertEqual(warmup_row['new_backend_invocations'], 2)
        self.assertEqual(warmup_row['new_recompilation_events'], 1)
        self.assertEqual(warmup_row['backend_compile_s'], 1.0)
        self.assertEqual(measured_row['backend_event_range'], [2, 3])
        self.assertEqual(measured_row['new_recompilation_events'], 0)
        self.assertEqual(measured_row['new_graph_breaks'], 2)
        self.assertEqual(session.call_context, None)
        self.assertEqual(session.save_count, 2)

    def test_reuse_call_is_zero_without_claiming_kernel_count(self):
        session = FakeSession()
        recorder = CompileRecorder(Solution(session))
        ticket = recorder.begin('load2', 'measured', 2)
        row = recorder.finish(ticket, elapsed_s=0.75)
        self.assertEqual(row['new_backend_invocations'], 0)
        self.assertTrue(row['no_new_backend_invocations'])
        self.assertEqual(row['backend_compile_s'], 0)
        self.assertIn('not device kernels', recorder.summary()['semantics'])

    def test_unknown_recompile_and_graph_break_counts_stay_unknown(self):
        session = FakeSession()
        recorder = CompileRecorder(Solution(session))
        session.graph_breaks = None
        ticket = recorder.begin('load1', 'warmup', 0)
        session.events.append({'is_recompile': None, 'duration_s': 0.3})
        row = recorder.finish(ticket)
        self.assertIsNone(row['new_recompilation_events'])
        self.assertIsNone(row['new_graph_breaks'])
        self.assertEqual(row['backend_compile_s'], 0.3)

    def test_missing_session_reports_unavailable_not_zero(self):
        recorder = CompileRecorder(Solution(None))
        ticket = recorder.begin('load1', 'measured', 0)
        row = recorder.finish(ticket, elapsed_s=0.5)
        self.assertFalse(row['available'])
        for key in ('backend_event_range', 'new_backend_invocations',
                    'new_recompilation_events', 'new_graph_breaks',
                    'backend_compile_s', 'no_new_backend_invocations'):
            self.assertIsNone(row[key], key)

    def test_nested_and_foreign_tickets_fail_without_closing_pending_call(self):
        recorder = CompileRecorder(Solution(FakeSession()))
        ticket = recorder.begin('load1', 'measured', 0)
        with self.assertRaisesRegex(RuntimeError, 'another call is pending'):
            recorder.begin('load1', 'measured', 1)
        with self.assertRaisesRegex(RuntimeError, 'different recorder'):
            CompileRecorder(Solution(FakeSession())).finish(ticket)
        self.assertIs(recorder.pending, ticket)
        row = recorder.finish_pending(RuntimeError('benchmark stopped'))
        self.assertEqual(row['error'], 'RuntimeError: benchmark stopped')
        self.assertIsNone(recorder.pending)
        self.assertIsNone(recorder.session.call_context)

    def test_wrong_ticket_does_not_close_the_active_call(self):
        recorder = CompileRecorder(Solution(FakeSession()))
        first = recorder.begin('load1', 'warmup', 0)
        recorder.finish(first)
        second = recorder.begin('load1', 'measured', 1)
        with self.assertRaisesRegex(RuntimeError, 'not the active call'):
            recorder.finish(first)
        self.assertIs(recorder.pending, second)
        recorder.finish(second)

    def test_save_errors_propagate_after_context_cleanup(self):
        session = FakeSession()
        recorder = CompileRecorder(Solution(session))
        ticket = recorder.begin('load1', 'measured', 0)
        session.save_error = OSError('sidecar is read-only')
        with self.assertRaisesRegex(OSError, 'sidecar is read-only'):
            recorder.finish(ticket)
        self.assertIsNone(recorder.pending)
        self.assertIsNone(session.call_context)
        self.assertEqual(len(recorder.calls), 1)


if __name__ == '__main__':
    unittest.main()
