"""Full-step FP32 Graph experiment on the frozen current MLP combination."""
from contextlib import contextmanager

from mlp_block_dispatch.solution import Solution as CurrentCombination


class Solution(CurrentCombination):
    team_name = 'full_step_decode_graph_experiment'
    decode_mode = 'graph'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        metadata = super().metadata
        for key in ('qkv_grouped','qk_joint_rope','mlp_fusion_installed'):
            if not metadata.get(key):raise ValueError('Required integration component absent: '+key)
        if metadata['attention_backend']!='sdpa-math' or len(self.model.transformer.h)!=27:
            raise ValueError('Expected current 27-layer math-SDPA integration')
        if self.model.training or any(p.dtype!=torch.float32 for p in self.model.parameters()):
            raise ValueError('Expected eval FP32 model')
        self.blocks = list(self.model.transformer.h)
        for block in self.blocks:
            if not hasattr(block,'_mlp_decode'):raise ValueError('Frozen native MLP binding absent')
        self.heads = self.model.config.n_head
        self.width = self.model.config.n_embd
        self.head_width = self.width//self.heads
        self.max_len = self.model.config.n_positions
        attention = self.blocks[0].attn
        # Same device-built expanded tables as the current combination; no CPU trig.
        probe = attention.qkv_proj.weight.new_empty((1,1,self.heads,attention.rotary_dim))
        self.sin, self.cos = self.rope_tables.fixed_pos_embedding(probe,seq_len=self.max_len)
        self.scales = [1.0/float(b.attn.scale_attn) for b in self.blocks]
        self._key = None
        self._graph = None
        self._capture_count = 0
        self._last_replays = 0
        self._last_logits = None
        self._decode_logits = None
        self._request = None
        self._clean = True
        from baseline.solution import AMINO_ACIDS
        self._output_chars = {int(self.tokenizer.token_to_id(letter)):letter for letter in AMINO_ACIDS}
        from full_step_graph.kernel import apply_joint_position
        self._rope = apply_joint_position

    @property
    def metadata(self):
        return dict(super().metadata, full_step_decode_mode=self.decode_mode,
                    full_step_graph=getattr(self,'_graph',None) is not None,
                    static_kv=True, kv_cache_optimization=True, device_position=True, merged_qkv_mlp_gemm=False,
                    prefill_path='unchanged current-combination model.forward',
                    decode_path='direct grouped QKV / device-position joint RoPE / fixed-capacity math SDPA / frozen native MLP',
                    graph_fallback=False)

    @contextmanager
    def _math(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):yield

    def _clear(self):
        for tensor in (*self._keys,*self._values):tensor.zero_()
        self._visible.zero_()
        self._input.zero_()
        self._position.zero_()
        self._counter.zero_()
        self._tokens.zero_()
        if self._decode_logits is not None:self._decode_logits.zero_()
        self._clean = True

    def reset(self):
        # Also called internally by generate: independence never relies on caller reset.
        if getattr(self,'_key',None) is not None:
            import torch
            with torch.inference_mode():self._clear()
        self._last_logits = None
        self._request = None
        self._last_replays = 0

    def _allocate(self, batch, capacity):
        import torch
        key = (batch,capacity)
        if self._key==key:return
        self._graph = None
        self._last_logits = None
        self._decode_logits = None
        self._key = key
        shape = (batch,self.heads,capacity,self.head_width)
        self._keys = [torch.zeros(shape,dtype=torch.float32,device=self.device) for _ in self.blocks]
        self._values = [torch.zeros_like(k) for k in self._keys]
        self._input = torch.zeros((batch,1),dtype=torch.long,device=self.device)
        self._position = torch.zeros((),dtype=torch.long,device=self.device)
        self._counter = torch.zeros((),dtype=torch.long,device=self.device)
        self._visible = torch.zeros(capacity,dtype=torch.bool,device=self.device)
        self._tokens = torch.zeros((batch,capacity),dtype=torch.long,device=self.device)
        self._clean = True

    def _step(self):
        """All 27 layers + greedy selection + device state update, no CPU positions."""
        import torch
        from torch.nn import functional as F
        batch = self._key[0]
        self._clean = False
        index = self._position.view(1)
        self._visible.index_fill_(0,index,True)
        h = self.model.transformer.drop(self.model.transformer.wte(self._input))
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
                q,self._keys[layer],self._values[layer],
                attn_mask=self._visible.view(1,1,1,-1),dropout_p=0.0,is_causal=False,
                scale=self.scales[layer])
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
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), self._math():
            for _ in range(3):
                # Reinitialize dummy positions: even tiny requests remain in bounds.
                self._clear()
                self._step()
            self._clear()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        # No exception fallback: a failed capture stops this experiment.
        with self._math(), torch.cuda.graph(graph):self._step()
        torch.cuda.synchronize(self.device)
        self._graph = graph
        self._capture_count += 1
        self._clear()  # Capture executes dummy work; no dummy state reaches prefill.
        print('FULL_STEP_GRAPH_CAPTURED batch=%d capacity=%d'%self._key,flush=True)

    def _replay_decode(self, steps):
        for _ in range(steps):self._graph.replay()
        self._last_replays = steps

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
            if self.decode_mode=='graph' and count>1 and self._graph is None:self._capture()
            self._clean = False
            current = torch.tensor(encoded,dtype=torch.long,device=self.device)
            # Real prefill of the current request, inside generate and its timer.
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
            if self.decode_mode=='graph':
                self._replay_decode(count-1)
                if count>1:self._last_logits = self._decode_logits
            else:
                with self._math():
                    for _ in range(count-1):self._step()
            self._request = dict(batch=batch,prefix=length,generated=count)
            tokens = self._tokens[:,:count].cpu().tolist()
        return [''.join(self._output_chars[int(t)] for t in row) for row in tokens]

    def diagnostics(self):
        """Explicitly outside benchmark timers; device counters verify replay progression."""
        import torch
        if self._request is None:raise ValueError('No completed request')
        torch.cuda.synchronize(self.device)
        return dict(request=self._request,mode=self.decode_mode,capacity=self._key[1],
                    capture_count=self._capture_count,graph_present=self._graph is not None,
                    replay_calls=self._last_replays,counter=int(self._counter.item()),
                    position=int(self._position.item()),visible=int(self._visible.sum().item()),
                    all_kv_fp32=all(t.dtype==torch.float32 for t in (*self._keys,*self._values)),
                    kv_pointers=[t.data_ptr() for t in (*self._keys,*self._values)])
