"""CPU-only checks for diagnostic window selection and conservative correspondence."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest

from current_fp32_bottlenecks import ReplayTiming, expected_route
from current_fp32_kernel_map import launch_key, tagged_attribute, tagged_part
from graph_replay_gate0 import Window
from review_current_fp32_bottlenecks import summarize


class Checks(unittest.TestCase):
    def test_windows_and_legacy_defaults(self):
        for first, steps in ((33, 10), (1, 8), (248, 8)):
            calls = []
            graph = SimpleNamespace(replay=lambda: calls.append('replay'))
            profile = SimpleNamespace(start=lambda: calls.append('start'), stop=lambda: calls.append('stop'))
            window = Window(graph, profile) if first == 33 else Window(graph, profile, first, steps)
            for _ in range(255):
                window.replay()
            self.assertEqual(calls.count('replay'), 255)
            self.assertEqual(calls.index('start'), first - 1)
            self.assertEqual(calls.index('stop'), first + steps)
            self.assertTrue(window.started and window.stopped)

    def test_preserves_actual_capacity(self):
        self.assertEqual(expected_route(dict(batch_size=8, prefix_tokens=32, new_tokens=256)), ('cap288', 8, 288))
        self.assertEqual(expected_route(dict(batch_size=8, prefix_tokens=32, new_tokens=8)), ('math', 8, 40))
        self.assertEqual(expected_route(dict(batch_size=4, prefix_tokens=512, new_tokens=64)), ('long-tile128', 4, 576))

    def test_profile_boundaries_drain_prior_replays_and_selected_work(self):
        calls = []
        graph = SimpleNamespace(replay=lambda: calls.append('replay'))
        profile = SimpleNamespace(start=lambda: calls.append('start'), stop=lambda: calls.append('stop'))
        window = Window(graph, profile, first=3, steps=2,
                        synchronize=lambda: calls.append('sync'),
                        phase=lambda label, count: calls.append((label, count)))
        for _ in range(5):
            window.replay()
        self.assertEqual(calls, ['replay', 'replay', ('drain_before_profile', 3), 'sync',
            ('profiler_start', 3), 'start', ('replay_window', 3), 'replay', 'replay',
            ('drain_after_profile_replays', 4), 'sync', ('profiler_stop', 4), 'stop',
            ('profiler_stopped', 4), 'replay'])

    def test_unprofiled_observer_only_records_boundary_events(self):
        calls = []
        torch = SimpleNamespace(cuda=SimpleNamespace(Event=lambda **kwargs:
            SimpleNamespace(record=lambda: calls.append('event'))))
        graph = SimpleNamespace(replay=lambda: calls.append('replay'))
        observer = ReplayTiming(graph, torch, 5)
        for _ in range(5):
            observer.replay()
        self.assertEqual(calls, ['event'] + ['replay'] * 5 + ['event'])
        self.assertEqual(len(observer.host_us), 5)

    def test_wrappers_restore_inherited_method_and_part_after_error(self):
        labels = set()
        torch = SimpleNamespace(profiler=SimpleNamespace(record_function=lambda name: nullcontext()))
        class Owner:
            def method(self, value):
                return value + 1
        owner = Owner()
        with tagged_attribute(owner, 'method', 'role', None, torch, labels):
            self.assertEqual(owner.method(3), 4)
        self.assertNotIn('method', owner.__dict__)
        parts = {'part': lambda: 7}
        original = parts['part']
        with self.assertRaises(ValueError):
            with tagged_part(parts, 'part', 'role', 0, torch, labels):
                self.assertEqual(parts['part'](), 7)
                raise ValueError('fixture')
        self.assertIs(parts['part'], original)

    def test_no_guess_for_missing_launch_configuration_or_aliased_symbol(self):
        events = []
        for index in range(8):
            events.append(dict(ph='X', cat='cuda_runtime', name='hipGraphLaunch', ts=index * 20,
                               dur=2, args={'correlation': index}))
            events.append(dict(ph='X', cat='kernel', name='triton_', ts=index * 20 + 3,
                               dur=10, args={'correlation': index}))
        self.assertIsNone(launch_key(events[1]))
        row = summarize(events, {'mapping': {}, 'unique_symbol_roles': {}})
        self.assertEqual(row['graph_launches'], 8)
        self.assertEqual(row['interior_launches_with_device_records'], 6)
        self.assertEqual(row['strict_role_us_per_replay'], {'unresolved': 10})
        self.assertEqual(row['unique_symbol_duration_coverage'], 0)

    def test_exact_configuration_and_observed_correspondence_are_distinct(self):
        events = []
        for index in range(8):
            events.append(dict(ph='X', cat='hip_runtime', name='hipGraphLaunch', ts=index * 20,
                               dur=2, args={'correlation': index}))
            events.append(dict(ph='X', cat='kernel', name='exact', ts=index * 20 + 3,
                               dur=4, args={'correlation': index, 'grid': [16, 1, 1], 'block': [256, 1, 1]}))
        key = launch_key(events[1])
        row = summarize(events, {'mapping': {key: 'attention'}, 'unique_symbol_roles': {'exact': 'attention'}})
        self.assertEqual(row['strict_role_us_per_replay']['attention'], 4)
        self.assertEqual(row['strict_duration_coverage'], 1)
        self.assertEqual(row['replay_activity_spans'][0]['uncovered_inside_span_us'], 0)
        self.assertEqual(row['between_replay_captured_gaps'][0]['captured_gap_us'], 16)
        # Different launch shape remains strict-unresolved, even with the same symbol.
        events[3]['args']['grid'] = [128, 1, 1]
        row = summarize(events, {'mapping': {key: 'attention'}, 'unique_symbol_roles': {'exact': 'attention'}})
        self.assertGreater(row['strict_role_us_per_replay']['unresolved'], 0)
        self.assertEqual(row['unique_symbol_duration_coverage'], 1)

    def test_duplicate_graph_correlation_is_unavailable(self):
        events = [dict(ph='X', cat='hip_runtime', name='hipGraphLaunch', ts=i, dur=1,
                       args={'correlation': 7}) for i in range(8)]
        events.append(dict(ph='X', cat='kernel', name='exact', ts=3, dur=4, args={'correlation': 7}))
        row = summarize(events, {'mapping': {}, 'unique_symbol_roles': {'exact': 'attention'}})
        self.assertEqual(row['status'], 'unavailable')
        self.assertEqual(row['interior_launches_with_device_records'], 0)


if __name__ == '__main__':
    unittest.main()
