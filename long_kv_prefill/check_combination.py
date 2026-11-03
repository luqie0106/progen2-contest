import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
from long_kv_prefill.summary import summarize


class TestCombination(unittest.TestCase):
    def test_entry_inherits_integration_and_enables_prefill(self):
        module_name = 'long_kv_attention.solution'
        fake = types.ModuleType(module_name)
        class Integration:
            def __init__(self): self.blocks = ['blocks']
            def generate(self): return 'unchanged generation'
        fake.Solution = Integration
        with patch.dict(sys.modules, {module_name: fake}), patch('full_prefill_compile.candidate.install', return_value={'enabled': False}) as install:
            spec = importlib.util.spec_from_file_location('combination_entry_test', Path(__file__).parent / 'solution.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            solution = module.Solution()
            self.assertTrue(solution.prefill_experiment['enabled'])
            self.assertEqual(solution.generate(), 'unchanged generation')
            install.assert_called_once_with(['blocks'])

    def test_abba_summary_and_token_gate(self):
        cases = [{'id': str(i)} for i in range(4)]
        def stage(value):
            return {'status': 'completed', 'warmup_per_load': 2, 'repeat_per_load': 3,
                'loads': [{'load_id': c['id'], 'runs': [{'time_s': value, 'exact_match': True,
                    'same': 64, 'total': 64} for _ in range(3)]} for c in cases]}
        stages = {'A1': stage(1), 'C1': stage(0.99), 'C2': stage(0.99), 'A2': stage(1)}
        result = summarize(stages, cases)
        self.assertAlmostEqual(result['sum_reduction_percent'], 1)
        self.assertTrue(result['all_regressions_below_1_percent'])
        stages['C1']['loads'][0]['runs'][0]['exact_match'] = False
        with self.assertRaisesRegex(ValueError, 'token'):
            summarize(stages, cases)

if __name__ == '__main__':
    unittest.main()
