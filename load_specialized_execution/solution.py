"""Shape-selected prefill replay on the unchanged 3321e466 decode engine."""
import os

from cross_module_gemm.solution import Solution as Control


SHAPES = ((1, 32, 256), (8, 32, 256), (4, 32, 512), (4, 512, 64))


def select_plan(shape, mask):
    return ('prefill-graph+joined-decode-graph'
            if shape in SHAPES and mask[SHAPES.index(shape)] == '1'
            else 'original-prefill+joined-decode-graph')


class Solution(Control):
    team_name = 'load_specialized_execution'

    def __init__(self, *args, **kwargs):
        self.plan_mask = os.environ.get('PROGEN_LOAD_PLAN_MASK', '1111')
        if len(self.plan_mask) != 4 or set(self.plan_mask) - {'0', '1'}:
            raise ValueError('PROGEN_LOAD_PLAN_MASK must contain four binary digits')
        super().__init__(*args, **kwargs)
        self._prefill_graph = None
        self._prefill_key = None
        self._prefill_input = None
        self._prefill_result = None
        self._prefill_captures = 0
        self._prefill_replays = 0
        self._prefill_forward_calls = 0
        self._request_tokens = None
        self._plan = None
        # Direct decode never calls model.forward. Dispatch occurs once per
        # request, not once per token or layer; original modules stay intact.
        self._original_prefill = self.model.forward
        self.model.forward = self._planned_prefill

    def _release_prefill(self):
        self._prefill_graph = None
        self._prefill_result = None
        self._prefill_input = None
        self._prefill_key = None

    def _allocate(self, batch, capacity):
        # Keep only the current shape, matching the parent's decode cache policy.
        if self._key != (batch, capacity):
            self._release_prefill()
        super()._allocate(batch, capacity)

    def _forward_prefill(self, **kwargs):
        self._prefill_forward_calls += 1
        return self._original_prefill(**kwargs)

    def _planned_prefill(self, **kwargs):
        import torch
        current = kwargs['input_ids']
        shape = (*current.shape, self._request_tokens)
        self._plan = select_plan(shape, self.plan_mask)
        if self._plan == 'original-prefill+joined-decode-graph':
            return self._forward_prefill(**kwargs)
        key = tuple(current.shape)
        if self._prefill_key != key:
            self._release_prefill()
            self._prefill_input = torch.empty_like(current)
            self._prefill_input.copy_(current)
            fixed = dict(kwargs, input_ids=self._prefill_input)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream), self._math():
                for _ in range(3):
                    result = self._forward_prefill(**fixed)
                del result
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            # No fallback or retry. Capture failure stops the candidate.
            with self._math(), torch.cuda.graph(graph):
                self._prefill_result = self._forward_prefill(**fixed)
            torch.cuda.synchronize(self.device)
            self._prefill_graph = graph
            self._prefill_key = key
            self._prefill_captures += 1
        self._prefill_input.copy_(current)
        self._prefill_graph.replay()
        self._prefill_replays += 1
        return self._prefill_result

    def generate(self, prefixes, max_new_tokens):
        self._request_tokens = int(max_new_tokens)
        self._prefill_replays = 0
        self._prefill_forward_calls = 0
        try:
            return super().generate(prefixes, max_new_tokens)
        finally:
            self._request_tokens = None

    def diagnostics(self):
        return dict(super().diagnostics(), plan=self._plan, plan_mask=self.plan_mask,
                    prefill_graph_present=self._prefill_graph is not None,
                    prefill_capture_count=self._prefill_captures,
                    prefill_replay_calls=self._prefill_replays,
                    prefill_forward_calls=self._prefill_forward_calls,
                    prefill_graph_id=id(self._prefill_graph),
                    decode_graph_id=id(self._graph))

    @property
    def metadata(self):
        mask = getattr(self, 'plan_mask', '1111')
        return dict(super().metadata, load_plan_mask=mask,
                    load_plans=[dict(batch=b, prompt=p, generate=g,
                                     plan=select_plan((b, p, g), mask)) for b, p, g in SHAPES],
                    prefill_path='shape-selected original model.forward or its HIP Graph replay',
                    numerical_acceptance='PENDING_FOUR_LOAD_DCU_TOKEN_GRAPH_AND_PERFORMANCE')
