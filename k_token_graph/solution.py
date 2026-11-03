"""B1 K-step capture of the unchanged integrated full decode step."""
from long_kv_attention.solution import Solution as Control


class Solution(Control):
    team_name = 'k_token_graph'

    def __init__(self, *args, k=2, **kwargs):
        if k not in (2, 4, 8):
            raise ValueError('Expected K=2/4/8')
        self.k = k
        self._chunk_graph = None
        self._chunk_logits = None
        self._replay_sizes = []
        super().__init__(*args, **kwargs)

    def _allocate(self, batch, capacity):
        if batch != 1:
            raise ValueError('B1 screen only; B8 requires a positive DCU screen')
        if self._key != (batch, capacity):
            self._chunk_graph = None
            self._chunk_logits = None
        super()._allocate(batch, capacity)

    def _capture(self):
        import torch
        # Keep the original one-step graph for the final incomplete chunk.
        super()._capture()
        self._single_logits = self._decode_logits
        self._chunk_size = min(self.k, self._key[1])
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), self._math():
            for _ in range(3):
                self._clear()
                for _ in range(self._chunk_size):
                    self._step()
            self._clear()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with self._math(), torch.cuda.graph(graph):
            for _ in range(self._chunk_size):
                self._step()
        torch.cuda.synchronize(self.device)
        self._chunk_graph = graph
        self._chunk_logits = self._decode_logits
        self._capture_count += 1
        self._clear()

    def _replay_decode(self, steps):
        chunks, tail = divmod(steps, self._chunk_size) if steps else (0, 0)
        self._replay_sizes = []
        for _ in range(chunks):
            self._chunk_graph.replay()
            self._replay_sizes.append(self._chunk_size)
        for _ in range(tail):
            self._graph.replay()
            self._replay_sizes.append(1)
        self._last_replays = chunks + tail
        if steps:
            self._decode_logits = self._single_logits if tail else self._chunk_logits

    def diagnostics(self):
        return dict(super().diagnostics(), k=self.k,
                    replay_sizes=list(self._replay_sizes),
                    intermediate_token_cpu_sync=False,
                    eos_policy='unchanged: argmax restricted to 20 amino acids; EOS excluded')
