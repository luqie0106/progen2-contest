"""Independent-row B4/B8 verifier, preserving the validated B1 computation."""
import time

from multi_token_verification.solution import Solution as B1
from multi_token_verification.lookup import plan_rows, commit_rows


class Solution(B1):
    team_name = 'multi_token_verification_independent_rows'

    def _allocate_rows(self, batch, capacity):
        import torch
        if getattr(self, '_row_key', None) == (batch, capacity):
            return
        self._row_key = (batch, capacity)
        # Padding has distinct physical slots beyond the logical request limit.
        # Finished rows may still participate in the rectangular GEMM, with
        # logits ignored. Their staging cannot overwrite committed positions.
        shape = (batch, self.heads, capacity + getattr(self, 'verification_padding', 16), self.head_width)
        self._row_keys = [torch.zeros(shape, dtype=torch.float32, device=self.device) for _ in self.blocks]
        self._row_values = [torch.zeros_like(key) for key in self._row_keys]
        self._rows_clean = True

    def reset(self):
        super().reset()
        if getattr(self, '_row_key', None) is not None and not self._rows_clean:
            import torch
            with torch.inference_mode():
                for tensor in (*self._row_keys, *self._row_values):
                    tensor.zero_()
            self._rows_clean = True

    def _verify_rows(self, inputs, positions, sizes, single_native=False, embedded=None):
        import torch
        from torch.nn import functional as F
        from cross_module_gemm.core import project

        batch, width = inputs.shape
        if single_native and (width != 1 or batch not in (1, 4, 8)):
            raise ValueError('Native single-step plans require [B1/B4/B8,1,D]')
        absolute = positions[:, None] + torch.arange(width, device=self.device)[None, :]
        cache_positions = torch.arange(self._row_keys[0].shape[2], device=self.device)
        mask = ((cache_positions[None, None, :] <= absolute[:, :, None])
                & (cache_positions[None, None, :] < (positions + sizes)[:, None, None]))
        rotary_width = self.sin.shape[1]
        # Only padded queries can exceed the model's context. Their logits are
        # ignored, and their keys are hidden from all valid query positions.
        table_positions = absolute.clamp_max(self.max_len - 1)
        sin = self.sin[table_positions].unsqueeze(2)
        cos = self.cos[table_positions].unsqueeze(2)
        scatter_index = absolute[:, None, :, None].expand(batch, self.heads, width, self.head_width)

        def rotate(tensor):
            rotary = tensor[..., :rotary_width]
            paired = torch.stack((-rotary[..., 1::2], rotary[..., ::2]), dim=-1).flatten(-2)
            return torch.cat((rotary * cos + paired * sin, tensor[..., rotary_width:]), dim=-1)

        h = self.model.transformer.drop(self.model.transformer.wte(inputs) if embedded is None else embedded)
        for layer, block in enumerate(self.blocks):
            x = block.ln_1(h)
            if single_native:
                qkv, mlp_input = self._joined_projection(layer, x)
            elif getattr(self, 'verification_joined_compiled', False):
                joined = self._compiled_linear(x, self._joined_weights[layer])
                qkv = joined[..., :3*self.width]
                mlp_input = joined[..., 3*self.width:] + self._joined_biases[layer]
            else:
                qkv, mlp_input = project(x, self._joined_weights[layer], self._joined_biases[layer], self.width)
            q, v, k = qkv.split(self.width, dim=-1)
            shape = (batch, width, self.heads, self.head_width)
            q = rotate(q.view(shape)).transpose(1, 2)
            k = rotate(k.view(shape)).transpose(1, 2)
            keys, values = self._row_keys[layer][:batch], self._row_values[layer][:batch]
            keys.scatter_(2, scatter_index, k)
            values.scatter_(2, scatter_index, v.view(shape).transpose(1, 2))
            out = F.scaled_dot_product_attention(q, keys, values,
                attn_mask=mask[:, None], dropout_p=0.0, is_causal=False, scale=self.scales[layer])
            out = out.transpose(1, 2).contiguous().view(batch, width, self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            mlp = block.mlp
            if single_native:
                mlp_out = self._joined_tail(layer, mlp_input)
            else:
                mlp_out = mlp.dropout(mlp.fc_out(mlp.act(mlp_input)))
            h = out + mlp_out + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))
        return self.allowed_ids[logits.index_select(-1, self.allowed_ids).argmax(dim=-1)]

    def prepare_rows(self, batch, capacity, max_k=16):
        """Input-independent shape warmup, outside complete generation timers."""
        import torch
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, capacity)
            self._rows_clean = False
            for width in range(1, max_k + 2):
                inputs = torch.zeros((batch, width), dtype=torch.long, device=self.device)
                positions = torch.arange(32, 32 + batch, dtype=torch.long, device=self.device)
                sizes = torch.full((batch,), width, dtype=torch.long, device=self.device)
                self._verify_rows(inputs, positions, sizes)
            torch.cuda.synchronize(self.device)
            self.reset()

    def generate(self, prefixes, max_new_tokens):
        import torch
        prefixes = self._check_prefixes(prefixes)
        self._metrics_batch = len(prefixes)
        if len(prefixes) == 1:
            return super().generate(prefixes, max_new_tokens)
        count, batch = int(max_new_tokens), len(prefixes)
        if batch not in (4, 8) or count <= 0 or self.candidate_k not in (4, 8, 16):
            raise ValueError('Expected B4/B8, positive count and K=4/8/16')
        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        length = len(encoded[0])
        if not length or any(len(row) != length for row in encoded) or length + count > self.max_len:
            raise ValueError('Invalid context lengths')
        self.iterations = []
        self.phase_times = {}
        with torch.cuda.device(self.device), torch.inference_mode(), self._math():
            self._allocate_rows(batch, length + count)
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
            del result
            self.phase_times['prefill_and_initial_state_wall_s'] = time.perf_counter() - started
            decode_started = time.perf_counter()
            while any(len(row) - length < count for row in histories):
                iteration_started = time.perf_counter()
                plan = plan_rows(histories, length, count, self.candidate_k)
                lookup_s = time.perf_counter() - iteration_started
                events = None
                if self.profile_iterations:
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                    events[0].record()
                launched = time.perf_counter()
                predicted = self._verify_rows(
                    torch.tensor(plan['inputs'], dtype=torch.long, device=self.device),
                    torch.tensor(plan['positions'], dtype=torch.long, device=self.device),
                    torch.tensor(plan['sizes'], dtype=torch.long, device=self.device))
                if events:
                    events[1].record()
                enqueue_s = time.perf_counter() - launched
                sync_started = time.perf_counter()
                actual = predicted.cpu().tolist()
                sync_s = time.perf_counter() - sync_started
                manage_started = time.perf_counter()
                rows = commit_rows(histories, plan, actual, length)
                if events:
                    events[2].record()
                self.iterations.append(dict(rows=rows, lookup_wall_s=lookup_s,
                    model_enqueue_wall_s=enqueue_s, download_sync_wall_s=sync_s,
                    management_enqueue_wall_s=time.perf_counter() - manage_started,
                    iteration_wall_s=time.perf_counter() - iteration_started,
                    matrix_rows=batch * len(plan['inputs'][0]),
                    useful_input_positions=sum(size for size, live in zip(plan['sizes'], plan['active']) if live),
                    events=events))
            self.phase_times['decode_wall_s'] = time.perf_counter() - decode_started
            self._row_final = dict(generated=[len(row) - length for row in histories],
                                  logical_kv_lengths=[len(row) - 1 for row in histories])
        return [''.join(self._output_chars[int(token)] for token in row[length:]) for row in histories]

    def take_metrics(self):
        import torch
        if self._metrics_batch == 1:
            return super().take_metrics()
        torch.cuda.synchronize(self.device)
        rows = []
        for iteration in self.iterations:
            row = dict(iteration)
            events = row.pop('events')
            if events:
                row['model_stream_ms'] = events[0].elapsed_time(events[1])
                row['commit_stream_interval_ms'] = events[1].elapsed_time(events[2])
            rows.append(row)
        return dict(phases=dict(self.phase_times), iterations=rows, **self._row_final,
                    kv_fp32=all(t.dtype == torch.float32 for t in (*self._row_keys, *self._row_values)))
