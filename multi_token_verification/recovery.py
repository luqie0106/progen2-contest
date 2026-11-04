"""Two independent experiments: all-miss single Graph, or active-row packing."""
import time

from multi_token_verification.batched import Solution as Prototype
from multi_token_verification.lookup import plan_rows, commit_rows, compact_indices
from multi_token_verification.adaptive import AdaptiveK, WideAdaptiveK, WideBackoffK, limit_plan, graph_width
from multi_token_verification.history import HistoryCandidates, history_plan
from multi_token_verification.fallback import fallback_predictions


class Solution(Prototype):
    experiment_mode = 'control'

    def _allocate_rows(self, batch, capacity):
        previous = getattr(self, '_row_key', None)
        super()._allocate_rows(batch, capacity)
        if previous != self._row_key:
            self._fallback_graphs = {}
            self._fallback_key = None
            self._verification_graphs = {}
            self._verification_graph_key = None

    def prepare_fallback(self, batch, capacity, all_buckets=False):
        """Capture one row-position-aware step on input-independent dummy state."""
        import torch
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, capacity)
            self._fallback_input = torch.zeros((batch, 1), dtype=torch.long, device=self.device)
            self._fallback_positions = torch.zeros(batch, dtype=torch.long, device=self.device)
            self._fallback_sizes = torch.ones(batch, dtype=torch.long, device=self.device)
            self._rows_clean = False
            buckets = [bucket for bucket in (1, 2, 4, 8) if bucket <= batch] if all_buckets else [batch]
            self._fallback_graphs = {}
            for bucket in buckets:
                inputs = self._fallback_input[:bucket]
                positions = self._fallback_positions[:bucket]
                sizes = self._fallback_sizes[:bucket]
                native = bucket in (1, 4, 8)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._verify_rows(inputs, positions, sizes, single_native=native)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = self._verify_rows(inputs, positions, sizes, single_native=native)
                torch.cuda.synchronize(self.device)
                self._fallback_graphs[bucket] = (graph, output)
            self._fallback_key = (batch, capacity)
            self.reset()

    fallback_predictions = fallback_predictions

    def prepare_compact(self, batch, capacity):
        """Warm every reachable bucket/width, including GELU's constexpr N."""
        import torch
        shapes = []
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, capacity)
            self._rows_clean = False
            for bucket in (1, 2, 4, 8):
                if bucket > batch:
                    continue
                for width in range(1, 18):
                    inputs = torch.zeros((bucket, width), dtype=torch.long, device=self.device)
                    positions = torch.zeros(bucket, dtype=torch.long, device=self.device)
                    sizes = torch.full((bucket,), width, dtype=torch.long, device=self.device)
                    self._verify_rows(inputs, positions, sizes)
                    shapes.append(dict(batch=bucket, width=width, gelu_elements=bucket * width * 4 * self.width))
            torch.cuda.synchronize(self.device)
            self.reset()
        return shapes

    def prepare_verification_graphs(self, batch, capacity, all_buckets=True, widths=(5, 9, 17)):
        """Capture requested fixed widths per active batch, outside timers."""
        import torch
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, capacity)
            self._verification_graphs = {}
            self._verification_inputs = {}
            self._verification_positions = torch.zeros(batch, dtype=torch.long, device=self.device)
            self._verification_sizes = torch.ones(batch, dtype=torch.long, device=self.device)
            self._rows_clean = False
            for width in widths:
                buffer = torch.zeros((batch, width), dtype=torch.long, device=self.device)
                self._verification_inputs[width] = buffer
                self._verification_sizes.fill_(width)
                buckets = [bucket for bucket in (1, 2, 4, 8) if bucket <= batch] if all_buckets else [batch]
                for bucket in buckets:
                    inputs = buffer[:bucket]
                    positions = self._verification_positions[:bucket]
                    sizes = self._verification_sizes[:bucket]
                    stream = torch.cuda.Stream(device=self.device)
                    stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._verify_rows(inputs, positions, sizes)
                    torch.cuda.current_stream(self.device).wait_stream(stream)
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = self._verify_rows(inputs, positions, sizes)
                    torch.cuda.synchronize(self.device)
                    self._verification_graphs[(bucket, width)] = (graph, output)
            self._verification_graph_key = (batch, capacity)
            self.reset()

    def verification_predictions(self, inputs, positions, sizes):
        batch, size = inputs.shape
        width = graph_width(size)
        if width == 1:
            return self.fallback_predictions(inputs, positions), width
        buffer = self._verification_inputs[width][:batch]
        buffer.zero_()
        buffer[:, :size].copy_(inputs)
        self._verification_positions[:batch].copy_(positions)
        self._verification_sizes[:batch].copy_(sizes)
        graph, output = self._verification_graphs[(batch, width)]
        graph.replay()
        return output[:, :size], width

    def generate(self, prefixes, max_new_tokens):
        if self.experiment_mode == 'control' or len(prefixes) == 1:
            return super().generate(prefixes, max_new_tokens)
        import torch
        prefixes = self._check_prefixes(prefixes)
        batch, count = len(prefixes), int(max_new_tokens)
        if self.experiment_mode not in ('fallback', 'compact', 'compact-fallback', 'adaptive', 'adaptive-graph', 'history-graph', 'history-wide'):
            raise ValueError('Unknown recovery experiment mode')
        if batch not in (4, 8) or count <= 0 or self.candidate_k not in ((4, 8, 16, 32, 64) if self.experiment_mode == 'history-wide' else (4, 8, 16)):
            raise ValueError('Expected B4/B8, positive count and K=4/8/16')
        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        length = len(encoded[0])
        if not length or any(len(row) != length for row in encoded) or length + count > self.max_len:
            raise ValueError('Invalid context lengths')
        self._metrics_batch = batch
        self.iterations, self.phase_times = [], {}
        use_compaction = self.experiment_mode in ('compact', 'compact-fallback', 'adaptive', 'adaptive-graph', 'history-graph', 'history-wide')
        use_graph = self.experiment_mode in ('fallback', 'compact-fallback', 'adaptive', 'adaptive-graph', 'history-graph', 'history-wide')
        wide_graph = self.experiment_mode in ('adaptive-graph', 'history-graph', 'history-wide')
        if self.experiment_mode == 'history-wide':
            policy = WideBackoffK(batch) if getattr(self, 'history_backoff', False) else WideAdaptiveK(batch)
        else:
            policy = AdaptiveK(batch) if self.experiment_mode in ('adaptive', 'adaptive-graph', 'history-graph') else None
        caches = [HistoryCandidates(self._output_chars) for _ in range(batch)] if self.experiment_mode in ('history-graph', 'history-wide') else None
        embedding_probe = getattr(self, 'embedding_probe', False)
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, length + count)
            if (use_graph and count > 1
                    and getattr(self, '_fallback_key', None) != self._row_key):
                raise ValueError('prepare_fallback must run for this request shape before generation')
            if use_graph and use_compaction and count > 1:
                expected = {bucket for bucket in (1, 2, 4, 8) if bucket <= batch}
                if set(self._fallback_graphs) != expected:
                    raise ValueError('Compacted Graph modes require prepare_fallback(all_buckets=True)')
            if wide_graph and count > 1 and getattr(self, '_verification_graph_key', None) != self._row_key:
                raise ValueError('prepare_verification_graphs must run before wide Graph generation')
            if not self._rows_clean:
                self.reset()
            self._rows_clean = False
            started = time.perf_counter()
            result = self.model(input_ids=torch.tensor(encoded, dtype=torch.long, device=self.device),
                use_cache=True, output_attentions=False, output_hidden_states=False, return_dict=True)
            for layer, (key, value) in enumerate(result.past_key_values):
                self._row_keys[layer][:, :, :length].copy_(key)
                self._row_values[layer][:, :, :length].copy_(value)
            logits = result.logits[:, -1].index_select(-1, self.allowed_ids)
            first = self.allowed_ids[logits.argmax(dim=-1)].cpu().tolist()
            histories = [row + [token] for row, token in zip(encoded, first)]
            if embedding_probe:
                prompt_tensor = torch.tensor(encoded, dtype=torch.long, device=self.device)
                prompt_mean = self.model.transformer.wte(prompt_tensor).mean(dim=1)
            del result
            self.phase_times['prefill_and_initial_state_wall_s'] = time.perf_counter() - started
            slots = list(range(batch))
            decode_started = time.perf_counter()
            while any(len(row) - length < count for row in histories):
                iteration_started = time.perf_counter()
                compact_started = time.perf_counter()
                payload = 0
                if use_compaction:
                    packed = compact_indices(histories, slots, length, count)
                    if packed is not None:
                        indices = torch.tensor(packed, dtype=torch.long, device=self.device)
                        for tensor in (*self._row_keys, *self._row_values):
                            tensor[:len(packed)].copy_(tensor.index_select(0, indices))
                            payload += tensor[0].numel() * len(packed) * tensor.element_size()
                        slots = [slots[index] for index in packed]
                compact_s = time.perf_counter() - compact_started
                current = [histories[slot] for slot in slots]
                lookup_started = time.perf_counter()
                limits = ([2] * batch if embedding_probe else policy.limits() if policy is not None else None)
                if embedding_probe:
                    active = [len(row) - length < count for row in current]
                    draft_inputs = torch.tensor([[row[-1], 0] for row in current], dtype=torch.long, device=self.device)
                    draft_positions = torch.tensor([len(row) - 1 for row in current], dtype=torch.long, device=self.device)
                    draft_sizes = torch.full((len(slots),), 2, dtype=torch.long, device=self.device)
                    draft_embedded = self.model.transformer.wte(draft_inputs)
                    draft_embedded[:, 1, :].copy_(prompt_mean[slots])
                    draft_predictions = self._verify_rows(draft_inputs, draft_positions, draft_sizes,
                                                          embedded=draft_embedded).cpu().tolist()
                    proposals = [prediction[:min(2, count - (len(row) - length) - 1)] if live else []
                                 for prediction, row, live in zip(draft_predictions, current, active)]
                    plan = limit_plan(current, dict(active=active, candidates=proposals,
                        positions=[len(row) - 1 for row in current]), [2] * len(slots))
                elif caches is not None:
                    plan = history_plan(current, [caches[slot] for slot in slots], length, count,
                                        [min(self.candidate_k, limits[slot]) for slot in slots])
                else:
                    plan = plan_rows(current, length, count, self.candidate_k)
                    if limits is not None:
                        plan = limit_plan(current, plan, [limits[slot] for slot in slots])
                lookup_s = time.perf_counter() - lookup_started
                launched = time.perf_counter()
                inputs = torch.tensor(plan['inputs'], dtype=torch.long, device=self.device)
                positions = torch.tensor(plan['positions'], dtype=torch.long, device=self.device)
                execution_width = inputs.shape[1]
                route = 'eager'
                if use_graph and not any(plan['candidates']):
                    predicted = self.fallback_predictions(inputs, positions)
                    route = 'single_graph'
                    if len(slots) == 2 and getattr(self, 'pad_two_fallback', False):
                        route = 'single_graph_padded_b4'
                else:
                    sizes = torch.tensor(plan['sizes'], dtype=torch.long, device=self.device)
                    if wide_graph:
                        predicted, execution_width = self.verification_predictions(inputs, positions, sizes)
                        route = 'verification_graph'
                    else:
                        predicted = self._verify_rows(inputs, positions, sizes)
                enqueue_s = time.perf_counter() - launched
                sync_started = time.perf_counter()
                actual = predicted.cpu().tolist()
                sync_s = time.perf_counter() - sync_started
                managed = time.perf_counter()
                committed = commit_rows(current, plan, actual, length)
                rows = [dict(active=False, candidates=0, accepted=0, advanced=0,
                             generated=len(history) - length, logical_kv_length=len(history) - 1)
                        for history in histories]
                for slot, row in zip(slots, committed):
                    rows[slot] = row
                if policy is not None and not embedding_probe:
                    policy.observe(rows)
                self.iterations.append(dict(rows=rows, route=route, bucket=len(slots), candidate_limits=limits,
                    compact_enqueue_wall_s=compact_s, compact_payload_bytes=payload,
                    lookup_wall_s=lookup_s, model_enqueue_wall_s=enqueue_s, download_sync_wall_s=sync_s,
                    management_enqueue_wall_s=time.perf_counter() - managed,
                    iteration_wall_s=time.perf_counter() - iteration_started,
                    matrix_rows=(4 if route == 'single_graph_padded_b4' else len(slots)) * execution_width,
                    unpadded_matrix_rows=len(slots) * len(plan['inputs'][0]),
                    useful_input_positions=sum(size for size, live in zip(plan['sizes'], plan['active']) if live),
                    events=None))
                if embedding_probe and len(self.iterations) >= 8:
                    break
            self.phase_times['decode_wall_s'] = time.perf_counter() - decode_started
            self._row_final = dict(generated=[len(row) - length for row in histories],
                                  logical_kv_lengths=[len(row) - 1 for row in histories])
        return [''.join(self._output_chars[int(token)] for token in row[length:]) for row in histories]
