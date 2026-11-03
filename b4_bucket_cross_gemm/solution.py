"""B4 long-generation buckets over the current cross-module GEMM decode."""
import time

from cross_module_gemm.core import joined_step
from cross_module_gemm.solution import Solution as FixedGraph
from full_step_graph.solution import Solution as FullStep
from graph_kv_bucketing.solution import Solution as Buckets


class Solution(FixedGraph):
    team_name = 'b4_bucket_cross_gemm_experiment'
    _bucket_step = joined_step(FullStep._step, bucketed=True)

    @property
    def metadata(self):
        return dict(super().metadata, bucket_route='B4/P32/G512 only',
                    bucket_route_active=getattr(self, '_bucket_enabled', False),
                    bucket_switch_kv_copy=False)

    def generate(self, prefixes, max_new_tokens):
        prefixes = self._check_prefixes(prefixes)
        enabled = (len(prefixes) == 4 and int(max_new_tokens) == 512
                   and all(len(self.tokenizer.encode(p).ids) == 32 for p in prefixes))
        if enabled != getattr(self, '_bucket_enabled', None):
            self._graph = None
            self._key = None
            self._short_graph = None
            self._bucket_logits = {}
        self._bucket_enabled = enabled
        if enabled:
            return Buckets.generate(self, prefixes, max_new_tokens)
        return super().generate(prefixes, max_new_tokens)

    def _allocate(self, batch, capacity):
        if self._key != (batch, capacity):
            self._short_graph = None
            self._bucket_logits = {}
            self._bucket_capture_s = []
        super()._allocate(batch, capacity)
        self._short_capacity = 288 if self._bucket_enabled else capacity
        self._active_capacity = capacity

    def _step(self):
        if self._bucket_enabled:
            return self._bucket_step()
        return super()._step()

    def _capture(self):
        if not self._bucket_enabled:
            return super()._capture()
        import torch
        self._bucket_kv_pointers = {}
        for capacity in (self._short_capacity, self._key[1]):
            self._active_capacity = capacity
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            super()._capture()
            torch.cuda.synchronize(self.device)
            self._bucket_capture_s.append(dict(capacity=capacity, seconds=time.perf_counter()-started))
            self._bucket_logits[capacity] = self._decode_logits
            self._bucket_kv_pointers[capacity] = [t.data_ptr() for t in (*self._keys, *self._values)]
            if capacity == self._short_capacity:
                self._short_graph = self._graph
        self._active_capacity = self._key[1]

    def diagnostics(self):
        result = super().diagnostics()
        result.update(bucket_route_active=self._bucket_enabled, bucket_route='B4/P32/G512 only')
        if self._bucket_enabled:
            result.update(short_capacity=self._short_capacity, long_capacity=self._key[1],
                          bucket_usage=self._bucket_usage, bucket_capture_s=self._bucket_capture_s,
                          bucket_kv_pointers=self._bucket_kv_pointers, kv_copy_at_switch=False)
        return result
