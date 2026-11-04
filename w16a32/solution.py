"""Load2/3 only: FP16-stored Joined and fc_out weights with FP32 compute.

Routes match the integrated Load2/3 scope exactly (Joined F168 shapes and the
split-K4 fc_out requests). Load1/4 and all other requests keep integration.
"""
from fc_out_integration.solution import Solution as Integration
from load23_scoped.config import JOINED_SHAPES
from w16a32.kernel import fc_out, joined


class HalfFCOut:
    def __init__(self, weight, bias):
        self.weight, self.bias = weight, bias
        self.compiled = None

    def __call__(self, x):
        y, self.compiled = fc_out(x, self.weight, self.bias)
        return y


class Solution(Integration):
    team_name = 'w16a32_load23'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        with torch.inference_mode():
            self._half_joined = tuple(w.to(torch.float16).contiguous() for w in self._joined_weights)
            self._fixed_fc_out = tuple(
                HalfFCOut(b.mlp.fc_out.weight.to(torch.float16).contiguous(), b.mlp.fc_out.bias)
                for b in self.blocks)
        self._graph = None

    def _half_projection(self, layer, x):
        return joined(x, self._half_joined[layer], self._joined_biases[layer])[0]

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        # Integration prepares verifiers inside super().__init__, before FP16 weights exist.
        # Tie Joined to the exact fc_out request scope; its toggle already drops the Graph.
        if hasattr(self, '_half_joined') and self._fc_out_enabled:
            if (batch, capacity) not in JOINED_SHAPES:
                raise ValueError('W16A32 fc_out scope outside Joined shapes')
            self._fp32_projection = self._joined_projection
            self._joined_projection = self._half_projection

    def generate(self, prefixes, max_new_tokens):
        # Multi-token Load1/4 may skip _allocate; never leave the FP16 Joined bound.
        if (len(prefixes), int(max_new_tokens)) not in ((8, 256), (4, 512)) \
                and getattr(self, '_joined_projection', None) == self._half_projection:
            self._joined_projection = self._fp32_projection
            self._graph = None
        return super().generate(prefixes, max_new_tokens)

    @property
    def metadata(self):
        return dict(super().metadata, w16a32_scope=sorted(JOINED_SHAPES),
                    weight_storage='fp16 for Joined and fc_out on Load2/3; fp32 compute and accumulation',
                    numerical_acceptance='PENDING_FULL_TOKEN_GATE')
