"""Load1: after a fully accepted verification round, verify up to 32 candidates in a width-33 Graph.

A second verifier Graph (same body as the accepted width-17 Load1 W16 Graph, M = 33 tiled HIP
Joined/fc_out/out_proj) is captured in __init__ on the same row KV buffers. Rule, fixed before
running: the next round uses K32 / width 33 only when the previous round proposed candidates and
accepted all of them, and the wide input stays inside the row buffer; otherwise K16 / width 17.
Same lookup and exact greedy acceptance. Load2/3/4 unchanged.
"""
import time

import load1_w16.solution as w16
import load14_verify_graph.solution as verify
from b8_qrope.solution import Solution as Accepted
from multi_token_verification.lookup import commit_rows, plan_rows

NARROW, WIDE = 17, 33


class Solution(Accepted):
    team_name = 'load1_w33'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        key = (1, 288)
        narrow = self._verify_graphs.pop(key)
        saved = (verify.WIDTH, w16.VERIFY_ROWS)
        verify.WIDTH = w16.VERIFY_ROWS = WIDE
        try:
            self._prepare_verify_graph(*key)
        finally:
            verify.WIDTH, w16.VERIFY_ROWS = saved
        self._wide_graph = self._verify_graphs.pop(key)
        self._verify_graphs[key] = narrow
        self._wide_rounds = 0

    def generate(self, prefixes, max_new_tokens):
        self._wide_rounds = 0
        return super().generate(prefixes, max_new_tokens)

    def _verify_rows(self, inputs, positions, sizes, single_native=False):
        width = inputs.shape[1]
        if self._eager_rows or single_native or self._last_route != 'verify-graph' or width <= NARROW:
            return super()._verify_rows(inputs, positions, sizes, single_native)
        state = self._wide_graph
        if inputs.shape[0] != state.inputs.shape[0] or width > WIDE:
            raise ValueError('Wide verifier Graph shape mismatch; no eager fallback')
        state.inputs.zero_()
        state.inputs[:, :width].copy_(inputs)
        state.positions.copy_(positions)
        state.sizes.copy_(sizes)
        state.graph.replay()
        self._verify_replays += 1
        self._wide_rounds += 1
        return state.output[:, :width]

    def _generate_rows(self, prefixes, count, capacity):
        import torch
        batch = len(prefixes)
        if batch != 1:
            raise ValueError('Wide verifier route is Load1 only')
        self._metrics_batch = batch
        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        length = len(encoded[0])
        if (not length or any(len(row) != length for row in encoded)
                or length + count != capacity or self.candidate_k != 16):
            raise ValueError('Verifier Graph route requires the prepared public shape and K16')
        self.iterations = []
        self.phase_times = {}
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, capacity)
            buffer = self._row_keys[0].shape[2]
            if not self._rows_clean:
                self.reset()
            self._rows_clean = False
            started = time.perf_counter()
            result = self.model(input_ids=torch.tensor(encoded, dtype=torch.long, device=self.device),
                                use_cache=True, output_attentions=False, output_hidden_states=False,
                                return_dict=True)
            for layer, (key, value) in enumerate(result.past_key_values):
                self._row_keys[layer][:, :, :length].copy_(key)
                self._row_values[layer][:, :, :length].copy_(value)
            logits = result.logits[:, -1].index_select(-1, self.allowed_ids)
            first = self.allowed_ids[logits.argmax(dim=-1)].cpu().tolist()
            histories = [row + [token] for row, token in zip(encoded, first)]
            del result
            self.phase_times['prefill_and_initial_state_wall_s'] = time.perf_counter() - started
            decode_started = time.perf_counter()
            wide = False
            while any(len(row) - length < count for row in histories):
                k = WIDE - 1 if wide and len(histories[0]) - 1 + WIDE <= buffer else self.candidate_k
                plan = plan_rows(histories, length, count, k)
                predicted = self._verify_rows(
                    torch.tensor(plan['inputs'], dtype=torch.long, device=self.device),
                    torch.tensor(plan['positions'], dtype=torch.long, device=self.device),
                    torch.tensor(plan['sizes'], dtype=torch.long, device=self.device))
                rows = commit_rows(histories, plan, predicted.cpu().tolist(), length)
                self.iterations.append(dict(rows=rows, events=None))
                wide = rows[0]['candidates'] > 0 and rows[0]['accepted'] == rows[0]['candidates']
            self.phase_times['decode_wall_s'] = time.perf_counter() - decode_started
            self._row_final = dict(generated=[len(row) - length for row in histories],
                                   logical_kv_lengths=[len(row) - 1 for row in histories])
        return [''.join(self._output_chars[int(token)] for token in row[length:]) for row in histories]

    @property
    def metadata(self):
        return dict(super().metadata, load1_w33='width-33 verifier Graph after a fully accepted round')
