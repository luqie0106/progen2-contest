#!/usr/bin/env python3
"""CPU composition regression with a fake compiler, not DCU/compiler acceptance."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from attention_core.core import install_sdpa
from attention_core.solution import Solution as AttentionSolution
from sdpa_compile.solution import Solution
from torch_compile.fixtures import definitions


class CompositionChecks(unittest.TestCase):
    def test_four_modes_preserve_fp32_and_isolate_attention_and_mlp(self):
        ns, config = definitions()
        torch.manual_seed(29)
        reference = ns['ProGenBlock'](config).eval()
        hidden = torch.randn(1, 4, config.hidden_size)
        with torch.inference_mode():
            expected = reference(hidden)[0]
        for sdpa in (False, True):
            for compiled in (False, True):
                def initialize(obj, *args):
                    import copy
                    obj.model = copy.deepcopy(reference)
                    obj.device = torch.device('cpu')
                    obj.attention_backend = 'sdpa-auto' if sdpa else 'original'
                    obj.qkv_layout = 'native'
                    obj.attention_modules = install_sdpa(obj.model, ns['ProGenAttention']) if sdpa else 0
                calls = []
                def compile_fn(fn, **kwargs):
                    calls.append(kwargs)
                    return fn
                env = {'PROGEN_COMPILE_SCOPE': 'compile-mlp' if compiled else 'original',
                       'PROGEN_COMPILE_MODE': 'default', 'PROGEN_COMPILE_DYNAMIC': 'auto',
                       'PROGEN_COMPILE_REPORT': ''}
                with patch.dict(os.environ, env), patch.object(AttentionSolution, '__init__', initialize), patch('torch.compile', compile_fn):
                    solution = Solution('', '', 'cpu')
                with torch.inference_mode(), patch('torch._dynamo.is_compiling', return_value=True):
                    actual = solution.model(hidden)[0]
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                self.assertEqual(len(calls), int(compiled))
                self.assertEqual(solution.compile_session.targets, ['mlp.forward'] if compiled else [])
                self.assertEqual(solution.attention_modules, int(sdpa))
                self.assertEqual(solution.metadata['attention_backend'], 'sdpa-auto' if sdpa else 'original')
                self.assertTrue(all(p.dtype == torch.float32 for p in solution.model.parameters()))
        self.assertNotIn('forward', reference.mlp.__dict__)
        self.assertNotIn('_attn', reference.attn.__dict__)

    def test_attention_compile_scope_is_rejected(self):
        with patch.dict(os.environ, {'PROGEN_COMPILE_SCOPE': 'compile-attention'}):
            with self.assertRaisesRegex(ValueError, 'original or compile-mlp'):
                Solution('', '', 'cpu')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
