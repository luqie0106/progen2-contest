#!/usr/bin/env python3
"""Test RoPE + SDPA composition without full model weights; not a Benchmark."""
import argparse
import copy
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from attention_core.core import install_sdpa
from baseline.solution import Solution as BaselineSolution
from rope_cache.core import install_rope_cache
from rope_sdpa.solution import Solution
from check_rope_cache import upstream_attention, capture_forward, assert_pair_equal


def check(device):
    attention_type, fixed = upstream_attention()
    torch.manual_seed(83)
    count, max_original_error, max_projection_error = 0, 0.0, 0.0
    for width, heads, rotary in ((1536, 16, 48), (64, 8, None)):
        config = NS(max_position_embeddings=64, attn_pdrop=0., resid_pdrop=0.,
                    hidden_size=width, num_attention_heads=heads, rotary_dim=rotary)
        for batch in (1, 2):
            original = attention_type(config).eval().to(device)
            sdpa = copy.deepcopy(original)
            combined = copy.deepcopy(original)
            keys = list(combined.state_dict())
            tables, rope_count = install_rope_cache(combined, attention_type, 64)
            assert rope_count == install_sdpa(combined, attention_type) == 1
            install_sdpa(sdpa, attention_type)
            assert list(combined.state_dict()) == keys
            assert combined.forward.__func__.__kwdefaults__['_forward'].__func__.__globals__[
                'fixed_pos_embedding'].__self__ is tables
            assert original.forward.__func__.__globals__['fixed_pos_embedding'] is fixed
            with patch('rope_cache.core._build_table', side_effect=AssertionError('table rebuild')):
                for lengths in ((8, 1, 3), (1, 1, 3), (8, 3, 1), (4,)):
                    past_original = past_sdpa = past_combined = None
                    for length in lengths:
                        hidden = torch.randn(batch, length, width, device=device)
                        ref = capture_forward(original, hidden, past_original)
                        sdpa_result = capture_forward(sdpa, hidden, past_sdpa)
                        result = capture_forward(combined, hidden, past_combined)
                        for stage in ('qkv', 'rotated_query_key_value', 'attention_output',
                                      'out_proj_input', 'present'):
                            assert_pair_equal(sdpa_result[stage], result[stage], 'SDPA vs combined ' + stage)
                        assert_pair_equal(ref['present'], result['present'], 'original vs combined KV')
                        torch.testing.assert_close(ref['final_output'][0], result['final_output'][0],
                                                   rtol=2e-5, atol=2e-6)
                        max_original_error = max(max_original_error, (ref['final_output'][0] - result['final_output'][0]).abs().max().item())
                        max_projection_error = max(max_projection_error, (sdpa_result['final_output'][0] - result['final_output'][0]).abs().max().item())
                        past_original, past_sdpa, past_combined = ref['present'], sdpa_result['present'], result['present']
                        count += 1

    # Exercise the real public constructor and generate/reset dispatch. Only
    # heavy baseline loading is substituted; actual RoPE and SDPA installers run.
    config = NS(max_position_embeddings=64, attn_pdrop=0., resid_pdrop=0.,
                hidden_size=64, num_attention_heads=8, rotary_dim=4)
    def fake_load(self, *_args, **_kwargs):
        self.model = nn.Module()
        self.model.transformer = nn.Module()
        block = nn.Module()
        block.attn = attention_type(config).eval().to(device)
        self.model.transformer.h = nn.ModuleList([block])
    with patch.object(BaselineSolution, '__init__', fake_load), \
         patch.dict(sys.modules, {'models.progen.modeling_progen': NS(ProGenAttention=attention_type)}), \
         patch.dict(os.environ, PROGEN_ATTENTION_BACKEND='sdpa-auto', PROGEN_QKV_LAYOUT='native'):
        solution = Solution('unused', 'unused', str(device))
        assert solution.metadata['rope_cached_modules'] == solution.metadata['patched_attention_modules'] == 1
        assert solution.metadata['rope_prepared_in_init'] and solution.metadata['precision'] == 'fp32'
        assert solution.metadata['rope_table_count'] == 1
        with patch.object(BaselineSolution, 'generate', return_value=['AC']) as generate:
            assert solution.generate(['prefix'], 2) == ['AC']
            generate.assert_called_once_with(['prefix'], 2)
        before = solution.rope_tables
        solution.reset()
        assert solution.rope_tables is before
        with patch('attention_core.core.F.scaled_dot_product_attention', side_effect=RuntimeError('backend failed')):
            try:
                solution.model.transformer.h[0].attn(torch.randn(1, 2, 64, device=device))
            except RuntimeError as exc:
                assert str(exc) == 'backend failed'
            else:
                raise AssertionError('SDPA failure was hidden')
    print(f'PASS: {count} composed forwards; exact SDPA/combined boundaries and original KV.')
    print(f'max_original_output_error={max_original_error:.9g}; '
          f'max_sdpa_combined_projection_error={max_projection_error:.9g} (reported separately)')
    print('PASS: public constructor, metadata, generation/reset dispatch and backend failure propagation.')
    print('Numerical check only; full-model sequence consistency and DCU speed remain unverified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', choices=('auto', 'math', 'flash'), default='auto')
    args = parser.parse_args()
    torch.set_num_threads(1)
    context = nullcontext()
    if args.backend != 'auto':
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
        except ImportError:
            context = torch.backends.cuda.sdp_kernel(enable_flash=args.backend == 'flash',
                enable_math=args.backend == 'math', enable_mem_efficient=False)
        else:
            context = sdpa_kernel(SDPBackend.MATH if args.backend == 'math' else SDPBackend.FLASH_ATTENTION)
    print(f'device={args.device}, backend={args.backend}, torch={torch.__version__}, hip={torch.version.hip}')
    with context:
        check(torch.device(args.device))


if __name__ == '__main__':
    main()
