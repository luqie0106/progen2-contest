"""Route attention out_proj [1536,1536] through the native rocBLAS plan for decode.

M-based routing (no phase context needed): decode always M in (1,4,8), prefill is
M = batch*32 (>=32), so checking M cleanly separates the two. Falls back to the
original Linear outside (1,4,8).

ROUTES_PROJ values are PLACEHOLDERS (-2 == ATen passthrough, identical to today).
Fill them from tools/enumerate_outproj_solutions.py output before measuring.
"""
import torch


# -2 == ATen passthrough (no change). Replace with the enumerated best solution
# index per M after running tools/enumerate_outproj_solutions.py on DCU.
ROUTES_PROJ = {'out_proj': {1: -2, 4: -2, 8: -2}}


class RoutedOutProj(torch.nn.Module):
    def __init__(self, original, routes, native):
        super().__init__()
        self.original = original
        self.weight = original.weight
        # out_proj has bias=False; a zero bias keeps LinearPlan's beta=1 path
        # bit-equivalent to the original mm(x, W^T).
        self.bias = original.bias if original.bias is not None else torch.zeros(
            original.weight.shape[0], dtype=original.weight.dtype, device=original.weight.device)
        self.plan = native.LinearPlan(self.weight, self.bias,
                                      {int(k): int(v) for k, v in routes.items()})

    def forward(self, x):
        m = x.numel() // x.shape[-1]
        if (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
                and self.weight.is_contiguous() and self.bias is not None
                and m in (1, 4, 8)):
            return self.plan.forward(x)
        return self.original(x)


def install(model, native, routes):
    blocks = list(model.transformer.h)
    if len(blocks) != 27 or model.training:
        raise ValueError('Expected 27 eval-mode ProGen blocks')
    for block in blocks:
        if type(block.attn.out_proj).__name__ == 'RoutedOutProj':
            raise ValueError('out_proj routing already installed')
        block.attn.out_proj = RoutedOutProj(block.attn.out_proj, routes, native).eval()
    return len(blocks)
