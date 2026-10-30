"""Experimental FP32 gelu_new kernel; numerical equivalence requires measurement."""
import ast
import inspect
import math
import textwrap

import torch


def validate_activation(activation):
    # Refuse to silently replace a different installed Transformers formula.
    source = ast.parse(textwrap.dedent(inspect.getsource(type(activation).forward)))
    returns = [n.value for n in ast.walk(source) if isinstance(n, ast.Return)]
    expected = ast.parse(
        '0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * '
        '(input + 0.044715 * torch.pow(input, 3.0))))', mode='eval').body
    if len(returns) != 1 or ast.dump(returns[0]) != ast.dump(expected):
        raise ValueError('Installed activation differs from the audited gelu_new expression')


class FusedNewGELU(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        validate_activation(original)
        # Imported only for this candidate. No eager fallback on unavailable Triton.
        from mlp_fusion.triton_gelu import fused_gelu
        self.kernel = fused_gelu

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise ValueError('Custom GELU supports inference only')
        if x.device.type != 'cuda' or x.dtype != torch.float32 or not x.is_contiguous():
            raise ValueError('Custom GELU requires contiguous FP32 CUDA/HIP input')
        return self.kernel(x)
