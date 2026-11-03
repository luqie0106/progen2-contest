"""Opt-in experiment: compile B4/L512 LayerNorm and MLP, leaving attention eager."""
import math
import types
import torch
import torch.nn.functional as F


def normalized_mlp(h, ln_weight, ln_bias, eps, wi, bi, wo, bo):
    x = F.layer_norm(h, (h.shape[-1],), ln_weight, ln_bias, eps)
    y = F.linear(x, wi, bi)
    # Same gelu_new formula as the frozen custom activation; numerical gate is mandatory.
    y = 0.5 * y * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (y + 0.044715 * y * y * y)))
    return x, F.linear(y, wo, bo)


def add_residual(attn, mlp, residual):
    return attn + mlp + residual


def install(blocks, backend='inductor'):
    """Install one shared fixed-shape compiled callable, preserving all other routes."""
    compiled = torch.compile(normalized_mlp, backend=backend, fullgraph=True, dynamic=False)
    add = torch.compile(add_residual, backend=backend, fullgraph=True, dynamic=False)
    state = {'enabled': False}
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
            return (h,) + (result[1:] if use_cache else result[2:])
        block.forward = types.MethodType(forward, block)
    return state
