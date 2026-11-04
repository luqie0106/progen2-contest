"""Request-local autoregressive Draft using a prefix of the target's layers.

Each row has its own KV: these states are never substituted for target KV.
"""
import torch


class LayerDraft:
    def __init__(self, model, allowed_ids, device, layers):
        self.model = model
        self.allowed_ids = allowed_ids
        self.device = device
        self.blocks = list(model.transformer.h[:layers])
        if not self.blocks or layers > len(model.transformer.h):
            raise ValueError('Invalid number of Draft layers')
        self.cache = None
        self.cached_tokens = 0
        self.snapshots = []

    def advance(self, tokens, cache):
        inputs = torch.tensor([tokens], dtype=torch.long, device=self.device)
        hidden = self.model.transformer.drop(self.model.transformer.wte(inputs))
        present = []
        for index, block in enumerate(self.blocks):
            output = block(hidden, layer_past=None if cache is None else cache[index],
                           use_cache=True, output_attentions=False)
            hidden = output[0]
            present.append(output[1])
        logits = self.model.lm_head(self.model.transformer.ln_f(hidden[:, -1:]))
        token = self.allowed_ids[logits.index_select(-1, self.allowed_ids).argmax(dim=-1)]
        return int(token.item()), tuple(present)

    def propose(self, history, limit):
        self.snapshots = []
        if not limit:
            return []
        # Catch up only with confirmed tokens, including any skipped cooldowns.
        missing = history[self.cached_tokens:-1]
        if missing:
            _, self.cache = self.advance(missing, self.cache)
            self.cached_tokens += len(missing)
        cache = self.cache
        token = history[-1]
        candidates = []
        for _ in range(limit):
            token, cache = self.advance([token], cache)
            candidates.append(token)
            self.snapshots.append(cache)
        return candidates

    def commit(self, accepted):
        if self.snapshots:
            # Snapshot 0 contains pending; subsequent snapshots contain one
            # more candidate. The final accepted candidate can be caught up
            # on the next proposal, so no speculative KV becomes confirmed.
            index = min(accepted, len(self.snapshots) - 1)
            self.cache = self.snapshots[index]
            self.cached_tokens += index + 1
        self.snapshots = []
