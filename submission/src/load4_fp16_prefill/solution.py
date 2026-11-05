"""Load4 (B4 x 575 prefill + one-shot verification): FP16 matrix-core projections in that Graph only.

The B4 x 575 prefill is compute-bound (M = 2300). Its captured Graph is re-captured with the 27 x 4
projection Linears (qkv_proj, out_proj, fc_in, fc_out) computing F.linear(x.half(), W16) with FP32
accumulation, cast back to FP32 before the FP32 bias add. LayerNorm, RoPE, attention, GELU, residuals,
lm_head and KV stay FP32. Other prefill shapes, Load1/2/3 decode and all other Graphs are unchanged.
This changes numerics for Load4 only; the full Token gate decides (accepted bar: >= 98% per load).
"""
from prefill_graph.solution import KWARGS, Solution as Accepted

SHAPE = (4, 575)
ROLES = (('attn', 'qkv_proj'), ('attn', 'out_proj'), ('mlp', 'fc_in'), ('mlp', 'fc_out'))


class Solution(Accepted):
    team_name = 'load4_fp16_prefill'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        from torch.nn import functional as F

        class HalfLinear(torch.nn.Module):
            def __init__(self, linear):
                super().__init__()
                self.weight = linear.weight.detach().half().contiguous()
                self.bias = linear.bias

            def forward(self, x):
                y = F.linear(x.half(), self.weight).float()
                return y if self.bias is None else y + self.bias

        swaps = []
        for block in self.blocks:
            for part, name in ROLES:
                owner = getattr(block, part)
                original = getattr(owner, name)
                if type(original) is not torch.nn.Linear:
                    raise ValueError('Expected nn.Linear %s.%s before FP16 prefill capture' % (part, name))
                swaps.append((owner, name, original, HalfLinear(original)))
        proxy = self.model
        if SHAPE not in proxy._graphs:
            raise ValueError('Accepted prefill Graph for %s missing' % (SHAPE,))
        with torch.cuda.device(self.device), torch.inference_mode():
            proxy._graphs.pop(SHAPE)
            torch.cuda.synchronize(self.device)
            for owner, name, _, half in swaps:
                setattr(owner, name, half)
            try:
                model = proxy._model
                ids = torch.zeros(SHAPE, dtype=torch.long, device=self.device)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream), self._math():
                    for _ in range(2):
                        model(input_ids=ids, **KWARGS)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with self._math(), torch.cuda.graph(graph):
                    output = model(input_ids=ids, **KWARGS)
                torch.cuda.synchronize(self.device)
                proxy._graphs[SHAPE] = (graph, ids, output)
            finally:
                for owner, name, original, _ in swaps:
                    setattr(owner, name, original)
        # The captured Graph reads these FP16 weights; keep them alive with the model.
        self._fp16_prefill_weights = [half for *_, half in swaps]
        self.reset()
        print('LOAD4_FP16_PREFILL_CAPTURED shape=%s linears=%d' % (SHAPE, len(swaps)), flush=True)

    @property
    def metadata(self):
        return dict(super().metadata, load4_fp16_prefill='B4x575 prefill Graph: FP16-input projections, FP32 accumulate/output')
