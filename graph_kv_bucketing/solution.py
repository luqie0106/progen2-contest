"""Two static attention views over one shared FP32 KV allocation."""
import time

from full_step_graph.solution import Solution as FixedGraph


class Solution(FixedGraph):
    team_name = 'graph_kv_two_bucket_experiment'

    @property
    def metadata(self):
        return dict(super().metadata, graph_kv_buckets=2, graph_fallback=False,
                    bucket_switch_kv_copy=False)

    def _allocate(self, batch, capacity):
        if self._key != (batch, capacity):
            self._short_graph = None
            self._bucket_logits = {}
            self._bucket_capture_s = []
        super()._allocate(batch, capacity)
        self._short_capacity = min(capacity, ((capacity//2+31)//32)*32)
        self._active_capacity = capacity

    def _step(self):
        # Same frozen operators and greedy rule; only K/V and mask views differ.
        import torch
        from torch.nn import functional as F
        batch = self._key[0]
        self._clean = False
        index = self._position.view(1)
        self._visible.index_fill_(0,index,True)
        h = self.model.transformer.drop(self.model.transformer.wte(self._input))
        length = self._active_capacity
        for layer,block in enumerate(self.blocks):
            x = block.ln_1(h)
            qkv = block.attn.qkv_proj(x)
            q,v,k = qkv.split(self.width,dim=-1)
            shape = (batch,1,self.heads,self.head_width)
            q,k = self._rope(q.view(shape),k.view(shape),self.sin,self.cos,self._position)
            q,k,v = q.transpose(1,2),k.transpose(1,2),v.view(shape).transpose(1,2)
            self._keys[layer].index_copy_(2,index,k)
            self._values[layer].index_copy_(2,index,v)
            out = F.scaled_dot_product_attention(
                q,self._keys[layer][:,:,:length],self._values[layer][:,:,:length],
                attn_mask=self._visible[:length].view(1,1,1,-1),dropout_p=0.0,
                is_causal=False,scale=self.scales[layer])
            out = out.transpose(1,2).contiguous().view(batch,1,self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            h = out + block._mlp_decode(x) + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))[:,0]
        self._last_logits = logits
        self._decode_logits = logits
        choice = logits.index_select(-1,self.allowed_ids).argmax(dim=-1)
        token = self.allowed_ids.index_select(0,choice).view(batch,1)
        self._tokens.index_copy_(1,self._counter.view(1),token)
        self._input.copy_(token)
        self._position.add_(1)
        self._counter.add_(1)

    def _capture(self):
        import torch
        capacities = sorted({self._short_capacity, self._key[1]})
        for capacity in capacities:
            self._active_capacity = capacity
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            super()._capture()
            torch.cuda.synchronize(self.device)
            self._bucket_capture_s.append(dict(capacity=capacity,seconds=time.perf_counter()-started))
            self._bucket_logits[capacity] = self._decode_logits
            if capacity == self._short_capacity:self._short_graph = self._graph
        # _graph is the long graph; both graphs retain separate private pools.
        self._active_capacity = self._key[1]

    def generate(self, prefixes, max_new_tokens):
        import torch
        prefixes = self._check_prefixes(prefixes)
        count = int(max_new_tokens)
        if count<=0:raise ValueError('max_new_tokens must be positive')
        encoded = [self.tokenizer.encode(p).ids for p in prefixes]
        lengths = {len(row) for row in encoded}
        if len(lengths)!=1 or not next(iter(lengths)):raise ValueError('Expected equal nonempty encoded prefixes')
        length = len(encoded[0]);batch = len(encoded)
        if batch not in (1,4,8):raise ValueError('Frozen native decode supports B1/B4/B8 only')
        if length+count>self.max_len:raise ValueError('Request exceeds model context')
        with torch.cuda.device(self.device), torch.inference_mode():
            self._allocate(batch,length+count)
            if not self._clean:self.reset()
            self._request = None
            self._last_replays = 0
            if count>1 and self._graph is None:self._capture()
            self._clean = False
            current = torch.tensor(encoded,dtype=torch.long,device=self.device)
            with self._math():
                result = self.model(input_ids=current,use_cache=True,output_attentions=False,
                                    output_hidden_states=False,return_dict=True)
            if len(result.past_key_values)!=len(self.blocks):raise ValueError('Incomplete prefill KV')
            for layer,(k,v) in enumerate(result.past_key_values):
                self._keys[layer][:,:,:length].copy_(k)
                self._values[layer][:,:,:length].copy_(v)
            logits = result.logits[:,-1]
            first = self.allowed_ids.index_select(0,logits.index_select(-1,self.allowed_ids).argmax(dim=-1))
            self._last_logits = logits
            self._tokens[:,0].copy_(first)
            self._input.copy_(first.view(batch,1))
            self._visible[:length].fill_(True)
            self._position.fill_(length)
            self._counter.fill_(1)
            del result
            short_steps = min(count-1,max(0,self._short_capacity-length))
            long_steps = count-1-short_steps
            # Known host lengths select graphs; no device read or KV copy at switch.
            for _ in range(short_steps):self._short_graph.replay()
            for _ in range(long_steps):self._graph.replay()
            self._last_replays = count-1
            if count>1:
                final_capacity = self._key[1] if long_steps else self._short_capacity
                self._last_logits = self._bucket_logits[final_capacity]
            self._bucket_usage = dict(short=short_steps,long=long_steps,
                                     switches=int(short_steps>0 and long_steps>0))
            self._request = dict(batch=batch,prefix=length,generated=count)
            tokens = self._tokens[:,:count].cpu().tolist()
        return [''.join(self._output_chars[int(t)] for t in row) for row in tokens]

    def diagnostics(self):
        p=self._request['prefix'];g=self._request['generated']
        short=self._bucket_usage['short'];long=self._bucket_usage['long']
        return dict(super().diagnostics(),short_capacity=self._short_capacity,
                    long_capacity=self._key[1],bucket_usage=self._bucket_usage,
                    bucket_effective_ranges=dict(short=[p+1,p+short] if short else None,
                        long=[p+short+1,p+g-1] if long else None),
                    bucket_capture_s=self._bucket_capture_s,kv_copy_at_switch=False)
