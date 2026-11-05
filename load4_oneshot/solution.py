"""Load4 (B4, G64): prefill and the first verification in one FP32 forward.

The prompt-history lookup (multi_token_verification.lookup.propose, same rule as K16) proposes up to
count - 1 tokens per row from the prefix itself. They are appended to the prefix (zero padding behind
shorter rows; causal attention keeps padding invisible to earlier positions) and one model forward
returns the first token and the greedy check of every proposal. Exact greedy prefix acceptance;
rows that are not complete continue with the unchanged K16 eager verifier from their committed KV.
Other requests keep the accepted routes.
"""
import time

from b8_qrope.solution import Solution as Accepted
from multi_token_verification.lookup import commit_rows, plan_rows, propose

ROUTE = (4, 64)


class Solution(Accepted):
    team_name = 'load4_oneshot'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self._oneshot_rows = None
        batch, count = ROUTE
        # Input-independent warmup of the B4 x (512 + 63) forward shape, outside any timer.
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            for _ in range(2):
                self.model(input_ids=torch.zeros((batch, 512 + count - 1), dtype=torch.long, device=self.device),
                           use_cache=True, output_attentions=False, output_hidden_states=False, return_dict=True)
            torch.cuda.synchronize(self.device)

    def generate(self, prefixes, max_new_tokens):
        prefixes = self._check_prefixes(prefixes)
        count = int(max_new_tokens)
        if (len(prefixes), count) != ROUTE:
            self._oneshot_rows = None
            return super().generate(prefixes, count)
        # Same request-state side effects as the accepted Load4 chain before batched.generate.
        self._verify_replays = 0
        if getattr(self, '_joined_projection', None) == self._half_projection:
            self._joined_projection = self._fp32_projection
            self._graph = None
        self._fc_request_tokens = count
        self._bind_fc(False)
        self._last_route = 'multi-k16'
        return self._generate_oneshot(prefixes, count)

    def _generate_oneshot(self, prefixes, count):
        import torch
        batch = len(prefixes)
        self._metrics_batch = batch
        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        length = len(encoded[0])
        if (not length or any(len(row) != length for row in encoded) or length + count > self.max_len
                or self.candidate_k != 16):
            raise ValueError('One-shot route requires equal nonempty prefixes and K16')
        width = length + count - 1
        self.iterations = []
        self.phase_times = {}
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, length + count)
            if self._row_keys[0].shape[2] < width:
                raise ValueError('Row KV buffer shorter than the one-shot input')
            if not self._rows_clean:
                self.reset()
            self._rows_clean = False
            started = time.perf_counter()
            proposals = [propose(row, count - 1) for row in encoded]
            inputs = [row + p + [0] * (count - 1 - len(p)) for row, p in zip(encoded, proposals)]
            result = self.model(input_ids=torch.tensor(inputs, dtype=torch.long, device=self.device),
                                use_cache=True, output_attentions=False, output_hidden_states=False,
                                return_dict=True)
            for layer, (key, value) in enumerate(result.past_key_values):
                self._row_keys[layer][:, :, :width].copy_(key)
                self._row_values[layer][:, :, :width].copy_(value)
            logits = result.logits[:, length - 1:].index_select(-1, self.allowed_ids)
            predicted = self.allowed_ids[logits.argmax(dim=-1)].cpu().tolist()
            del result
            histories, self._oneshot_rows = [], []
            for row, candidates, prediction in zip(encoded, proposals, predicted):
                # Position length + i holds candidates[i]; its logits give prediction[i + 1].
                emitted = [prediction[0]]
                for i, candidate in enumerate(candidates):
                    if candidate != emitted[-1]:
                        break
                    emitted.append(prediction[i + 1])
                histories.append(row + emitted)
                self._oneshot_rows.append(dict(proposed=len(candidates), emitted=len(emitted)))
            self.phase_times['prefill_and_initial_state_wall_s'] = time.perf_counter() - started
            decode_started = time.perf_counter()
            # Unfinished rows: unchanged K16 eager verifier; stale slots beyond each row's committed
            # length are masked by sizes and overwritten by the next scatter.
            while any(len(row) - length < count for row in histories):
                iteration_started = time.perf_counter()
                plan = plan_rows(histories, length, count, self.candidate_k)
                lookup_s = time.perf_counter() - iteration_started
                launched = time.perf_counter()
                predicted = self._verify_rows(
                    torch.tensor(plan['inputs'], dtype=torch.long, device=self.device),
                    torch.tensor(plan['positions'], dtype=torch.long, device=self.device),
                    torch.tensor(plan['sizes'], dtype=torch.long, device=self.device))
                enqueue_s = time.perf_counter() - launched
                sync_started = time.perf_counter()
                actual = predicted.cpu().tolist()
                sync_s = time.perf_counter() - sync_started
                manage_started = time.perf_counter()
                rows = commit_rows(histories, plan, actual, length)
                self.iterations.append(dict(rows=rows, lookup_wall_s=lookup_s,
                    model_enqueue_wall_s=enqueue_s, download_sync_wall_s=sync_s,
                    management_enqueue_wall_s=time.perf_counter() - manage_started,
                    iteration_wall_s=time.perf_counter() - iteration_started,
                    matrix_rows=batch * len(plan['inputs'][0]),
                    useful_input_positions=sum(s for s, live in zip(plan['sizes'], plan['active']) if live),
                    events=None))
            self.phase_times['decode_wall_s'] = time.perf_counter() - decode_started
            self._row_final = dict(generated=[len(row) - length for row in histories],
                                   logical_kv_lengths=[len(row) - 1 for row in histories])
        return [''.join(self._output_chars[int(token)] for token in row[length:length + count])
                for row in histories]

    @property
    def metadata(self):
        return dict(super().metadata, load4_oneshot='B4/G64 prefill + prompt-lookup verification in one forward')
