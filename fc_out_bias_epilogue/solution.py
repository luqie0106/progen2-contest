"""One fc_out bias-epilogue candidate using the existing Inductor GEMM tooling."""
import os
from long_kv_attention.solution import Solution as Control


def linear(x, weight, bias):
    import torch.nn.functional as F
    return F.linear(x, weight, bias)


def make_projection():
    import torch
    from tools.bench_joined_gemm_inductor import compile_options
    options, _ = compile_options()
    options.update(max_autotune_gemm_backends='TRITON', epilogue_fusion=True)
    return torch.compile(linear, fullgraph=True, dynamic=False, options=options)


class Solution(Control):
    team_name = 'fc_out_bias_epilogue'

    def __init__(self, *args, **kwargs):
        self.fc_out_batches = tuple(int(b) for b in os.environ['FC_OUT_BIAS_BATCHES'].split(','))
        if not self.fc_out_batches or not set(self.fc_out_batches).issubset({1,4,8}):
            raise ValueError('Expected frozen public batch dispatch')
        super().__init__(*args, **kwargs)
        import torch
        self._compiled_fc_out = make_projection()
        weight, bias = self.blocks[0].mlp.fc_out.weight, self.blocks[0].mlp.fc_out.bias
        with torch.inference_mode():
            for batch in self.fc_out_batches:
                x = torch.zeros((batch,1,6144), device=self.device, dtype=torch.float32)
                self._compiled_fc_out(x, weight, bias)
            torch.cuda.synchronize(self.device)

    def _joined_tail(self, layer, x):
        parts = self._joined_parts[layer]
        activation = parts['act'](x)
        if x.shape[0] in self.fc_out_batches:
            fc_out = self.blocks[layer].mlp.fc_out
            output = self._compiled_fc_out(activation, fc_out.weight, fc_out.bias)
        else:
            output = parts['fc_out'](activation)
        return parts['dropout'](output)

    @property
    def metadata(self):
        return dict(super().metadata, fc_out_bias_batches=self.fc_out_batches,
                    fc_out_candidate='inductor-triton-FP32-bias-epilogue',
                    numerical_acceptance='PENDING_FULL_TOKEN_GATE')
