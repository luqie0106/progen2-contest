"""Single shared-input projection candidate on the accepted full Graph control."""
from full_step_graph.solution import Solution as Control
from cross_module_gemm.core import joined_step, original_mlp_parts, project


class Solution(Control):
    team_name = 'cross_module_gemm_experiment'
    _step = joined_step(Control._step)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self._joined_weights = []
        self._joined_biases = []
        self._joined_parts = []
        with torch.inference_mode():
            for block in self.blocks:
                qkv, mlp = block.attn.qkv_proj, block.mlp
                if (not block.attn._qkv_grouped or qkv.bias is not None
                        or qkv.weight.shape != (3*self.width, self.width)
                        or mlp.fc_in.weight.shape != (4*self.width, self.width)
                        or mlp.fc_in.bias is None):
                    raise ValueError('Unexpected grouped QKV/MLP weight contract')
                self._joined_parts.append(original_mlp_parts(block))
                self._joined_weights.append(torch.cat((qkv.weight, mlp.fc_in.weight), dim=0))
                self._joined_biases.append(mlp.fc_in.bias)

    def _joined_projection(self, layer, x):
        return project(x, self._joined_weights[layer], self._joined_biases[layer], self.width)

    def _joined_tail(self, layer, x):
        parts = self._joined_parts[layer]
        return parts['dropout'](parts['fc_out'](parts['act'](x)))

    @property
    def metadata(self):
        return dict(super().metadata,
                    merged_qkv_mlp_gemm=bool(getattr(self, '_joined_weights', [])),
                    cross_module_candidate='A-decode-only',
                    decode_path='joined grouped-QKV/fc_in / unchanged joint RoPE / math SDPA / native fc_out',
                    joined_weight_bytes=sum(w.numel()*w.element_size()
                                            for w in getattr(self, '_joined_weights', [])),
                    numerical_acceptance='PENDING_REAL_DCU_LOCAL_AND_FULL_TOKEN_GATES')
