#!/usr/bin/env python3
"""CPU constructor/dispatch checks; no Triton execution or full model inference."""
import io
import os
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from baseline.solution import Solution as Baseline
from check_mlp_fusion import NewGELU
from check_rope_cache import upstream_attention
from mlp_fusion.gelu import FusedNewGELU
from rope_fp32_fused.core import FusedRopeTables
from rope_fp32_fused.solution import Solution as FusedRopeSolution
from rope_fp32_fused_mlp.solution import Solution
from rope_sdpa.solution import Solution as RopeSDPA


class ProGenMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_in = nn.Linear(64, 256)
        self.act = NewGELU()
        self.fc_out = nn.Linear(256, 64)


class Checks(unittest.TestCase):
    @contextmanager
    def constructor(self, *, include_mlp=True):
        attention_type, _ = upstream_attention()
        config = NS(max_position_embeddings=64, attn_pdrop=0., resid_pdrop=0.,
                    hidden_size=64, num_attention_heads=8, rotary_dim=4)
        captured = {}

        def load(solution, *_args, **_kwargs):
            model = nn.Module()
            model.transformer = nn.Module()
            blocks = []
            for _ in range(2):
                block = nn.Module()
                block.attn = attention_type(config)
                if include_mlp:
                    block.mlp = ProGenMLP()
                blocks.append(block)
            model.transformer.h = nn.ModuleList(blocks)
            model.other_act = NewGELU()
            solution.model = model.eval()
            captured['parameters'] = list(model.parameters())
            captured['keys'] = list(model.state_dict())
            captured['other_act'] = model.other_act

        # Only the heavyweight loader and lazy Triton import are substituted.
        # Real RoPE/SDPA installers and the audited GELU wrapper execute on CPU.
        with patch.object(Baseline, '__init__', load), \
             patch.dict(sys.modules, {
                 'models.progen.modeling_progen': NS(ProGenAttention=attention_type),
                 'mlp_fusion.triton_gelu': NS(fused_gelu=lambda x: x)}), \
             redirect_stdout(io.StringIO()):
            yield captured

    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_real_parent_installers_metadata_and_parameter_identity(self):
        with self.constructor() as captured:
            solution = Solution('unused', 'unused', 'cpu')
        self.assertIsInstance(solution, FusedRopeSolution)
        self.assertIsInstance(solution.rope_tables, FusedRopeTables)
        info = solution.metadata
        for key in ('rope_cache', 'rope_expanded', 'rope_fp32_fused', 'mlp_fusion_installed'):
            self.assertTrue(info[key], key)
        self.assertEqual(info['precision'], 'fp32')
        self.assertEqual(info['attention_backend'], 'sdpa-math')
        self.assertEqual(info['qkv_layout'], 'native')
        self.assertEqual(info['mlp_variant'], 'custom-gelu')
        self.assertEqual(info['mlp_dtype'], 'float32')
        self.assertEqual(info['patched_attention_modules'], 2)
        self.assertEqual(info['patched_mlp_modules'], 2)
        self.assertFalse(info['compile_enabled'])
        self.assertFalse(info['kv_cache_optimization'])
        self.assertFalse(hasattr(solution, 'compile_session'))
        self.assertEqual(list(solution.model.state_dict()), captured['keys'])
        self.assertTrue(all(a is b for a, b in zip(solution.model.parameters(), captured['parameters'])))
        self.assertTrue(all(p.dtype == torch.float32 for p in solution.model.parameters()))
        self.assertIs(solution.model.other_act, captured['other_act'])
        for block in solution.model.transformer.h:
            self.assertIsInstance(block.mlp.act, FusedNewGELU)
            self.assertFalse(block.mlp.act.training)
            original = block.attn.forward.__func__.__kwdefaults__['_forward']
            self.assertIs(original.__func__.__globals__['apply_rotary_pos_emb'].__self__, solution.rope_tables)
        # The original entry retains its original default; the new one selects Math.
        self.assertEqual(RopeSDPA.default_attention_backend, 'sdpa-auto')
        self.assertNotIn('PROGEN_ATTENTION_BACKEND', os.environ)

    def test_generation_reset_and_math_context(self):
        with self.constructor():
            solution = Solution('unused', 'unused', 'cpu')
        calls = []

        def generate(_self, prefixes, tokens):
            calls.append((prefixes, tokens, torch.backends.cuda.math_sdp_enabled(),
                          torch.backends.cuda.flash_sdp_enabled(),
                          torch.backends.cuda.mem_efficient_sdp_enabled()))
            return ['AC']

        with patch.object(Baseline, 'generate', generate):
            self.assertEqual(solution.generate(['prefix'], 2), ['AC'])
        self.assertEqual(calls, [(['prefix'], 2, True, False, False)])
        tables = solution.rope_tables
        solution.reset()
        self.assertIs(solution.rope_tables, tables)

    def test_reject_incompatible_environment_before_loading(self):
        for key, value in (('PROGEN_ATTENTION_BACKEND', 'sdpa-auto'),
                           ('PROGEN_ATTENTION_BACKEND', 'sdpa-flash'),
                           ('PROGEN_QKV_LAYOUT', 'contiguous'),
                           ('PROGEN_MLP_VARIANT', 'compile-gelu'),
                           ('PROGEN_MLP_VARIANT', 'compile-mlp'),
                           ('PROGEN_MLP_VARIANT', 'eager'),
                           ('PROGEN_MLP_DTYPE', 'float16')):
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}), \
                 patch.object(Baseline, '__init__') as load:
                with self.assertRaisesRegex(ValueError, key):
                    Solution('unused', 'unused')
                load.assert_not_called()

    def test_missing_mlp_and_kernel_import_failure_propagate(self):
        with self.constructor(include_mlp=False):
            with self.assertRaisesRegex(ValueError, 'No ProGenMLP'):
                Solution('unused', 'unused', 'cpu')
        with self.constructor(), patch('mlp_fusion.gelu.FusedNewGELU', side_effect=ImportError('Triton missing')):
            with self.assertRaisesRegex(ImportError, 'Triton missing'):
                Solution('unused', 'unused', 'cpu')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
