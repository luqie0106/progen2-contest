import math
import unittest
import torch
from full_prefill_compile.candidate import install, normalized_mlp

class Attention(torch.nn.Module):
    def forward(self, x, **kwargs):
        return (x * 0.2, ('key', 'value'))
class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc_in = torch.nn.Linear(8, 16)
        self.fc_out = torch.nn.Linear(16, 8)
        self.dropout = torch.nn.Dropout(0)
    def forward(self, x):
        return self.dropout(self.fc_out(torch.nn.functional.gelu(self.fc_in(x), approximate='tanh')))
class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = torch.nn.LayerNorm(8)
        self.attn = Attention()
        self.mlp = MLP()
    def forward(self, hidden_states, layer_past=None, attention_mask=None, head_mask=None, use_cache=False, output_attentions=False):
        x = self.ln_1(hidden_states)
        out = self.attn(x, layer_past=layer_past, attention_mask=attention_mask, head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions)
        h = out[0] + self.mlp(x) + hidden_states
        return (h,) + (out[1:] if use_cache else out[2:])
class TestCandidate(unittest.TestCase):
    def test_gelu_uses_frozen_cubic_association(self):
        torch.manual_seed(121)
        h = torch.randn(4, 512, 8)
        eye = torch.eye(8)
        bias = torch.zeros(8)
        with torch.inference_mode():
            x, actual = normalized_mlp(h, torch.ones(8), bias, 1e-5,
                                       eye, bias, eye, bias)
            cubic = (x * x) * x
            expected = (0.5 * x) * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * cubic)))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_routes_and_cache_contract(self):
        torch.manual_seed(42)
        b = Block().eval()
        x = torch.randn(4,512,8)
        with torch.inference_mode():
            expected = b(x, use_cache=True)
            state = install([b], backend='eager')
            state['enabled'] = True
            state['diagnostics_enabled'] = True
            got = b(x, use_cache=True)
            state['diagnostics_enabled'] = False
            self.assertEqual(len(state['diagnostics']), 1)
            self.assertEqual(state['diagnostics'][0]['layernorm']['total'], x.numel())
            torch.testing.assert_close(got[0], expected[0], rtol=1e-5, atol=1e-6)
            self.assertEqual(got[1:], expected[1:])
            self.assertEqual(len(b(x, use_cache=False)), 1)
            short = torch.randn(4,1,8)
            state['enabled'] = False
            ref = b(short, layer_past=('key', 'value'), use_cache=True)
            state['enabled'] = True
            actual = b(short, layer_past=('key', 'value'), use_cache=True)
            torch.testing.assert_close(ref[0], actual[0], rtol=0, atol=0)
if __name__ == '__main__': unittest.main()
