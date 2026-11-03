"""Opt-in experiment: compile B4/L512 LayerNorm and MLP, leaving attention eager."""
import math
import types
import torch
import torch.nn.functional as F


def normalized_mlp(h, ln_weight, ln_bias, eps, wi, bi, wo, bo):
    x = F.layer_norm(h, (h.shape[-1],), ln_weight, ln_bias, eps)
    y = F.linear(x, wi, bi)
    # Preserve the frozen Triton GELU multiplication order. Inductor may still
    # fuse arithmetic, so actual DCU equivalence must be checked independently.
    cubic = (y * y) * y
    y = (0.5 * y) * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (y + 0.044715 * cubic)))
    return x, F.linear(y, wo, bo)


def add_residual(attn, mlp, residual):
    return attn + mlp + residual


def install(blocks, backend='inductor'):
    """Install one shared fixed-shape compiled callable, preserving all other routes."""
    compiled = torch.compile(normalized_mlp, backend=backend, fullgraph=True, dynamic=False)
    add = torch.compile(add_residual, backend=backend, fullgraph=True, dynamic=False)
    state = {'enabled': False, 'diagnostics_enabled': False, 'diagnostics': []}
    for block in blocks:
        if block.training or block.mlp.training or block.mlp.dropout.training:
            raise ValueError('Eval mode required')
        original = block.forward
        def forward(self, hidden_states, layer_past=None, attention_mask=None,
                    head_mask=None, use_cache=False, output_attentions=False, _original=original):
            if not (state['enabled'] and layer_past is None and hidden_states.ndim == 3
                    and tuple(hidden_states.shape[:2]) == (4, 512)):
                return _original(hidden_states, layer_past=layer_past, attention_mask=attention_mask,
                                 head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions)
            ln, mlp = self.ln_1, self.mlp
            x, feed = compiled(hidden_states, ln.weight, ln.bias, ln.eps,
                               mlp.fc_in.weight, mlp.fc_in.bias, mlp.fc_out.weight, mlp.fc_out.bias)
            result = self.attn(x, layer_past=layer_past, attention_mask=attention_mask,
                               head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions)
            h = add(result[0], feed, hidden_states)
            if state['diagnostics_enabled']:
                # Diagnostic-only: compare on identical incoming tensors outside timing.
                ref_x = ln(hidden_states)
                ref_feed = mlp(ref_x)
                ref_h = result[0] + ref_feed + hidden_states
                def metrics(actual, reference):
                    diff = (actual - reference).abs()
                    return {'max_abs': float(diff.max().item()),
                            'mismatched': int((~torch.isclose(actual, reference, rtol=1e-4, atol=1e-5)).sum().item()),
                            'total': actual.numel()}
                state['diagnostics'].append({'layer': len(state['diagnostics']),
                    'layernorm': metrics(x, ref_x), 'mlp': metrics(feed, ref_feed),
                    'residual_with_same_attention': metrics(h, ref_h)})
            return (h,) + (result[1:] if use_cache else result[2:])
        block.forward = types.MethodType(forward, block)
    return state
