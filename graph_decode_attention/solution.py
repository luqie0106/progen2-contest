"""Latest integration with only the direct Graph Decode Attention replaced."""
from cross_module_gemm.solution import Solution as Control
from graph_decode_attention.runtime import attention, load_kernel


class Solution(Control):
    team_name = 'graph_decode_attention'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._attention_native = load_kernel()
        self._attention_calls = 0

    def _attend(self, layer, q):
        self._attention_calls += 1  # Runs only during warmup/capture, never replay.
        return attention(self._attention_native, q, self._keys[layer], self._values[layer],
                         self._visible, self._position, self.scales[layer])

    @property
    def metadata(self):
        return dict(super().metadata, decode_attention='A-full-row-serial-fma',
                    decode_path='joined QKV/fc_in / joint RoPE / HIP Q1 FP32 attention / native fc_out',
                    numerical_acceptance='NOT_TESTED; requires operator, Graph and full Token gates')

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
            qkv, mlp_input = self._joined_projection(layer, x)
            q,v,k = qkv.split(self.width,dim=-1)
            shape = (batch,1,self.heads,self.head_width)
            q,k = self._rope(q.view(shape),k.view(shape),self.sin,self.cos,self._position)
            q,k,v = q.transpose(1,2),k.transpose(1,2),v.view(shape).transpose(1,2)
            self._keys[layer].index_copy_(2,index,k)
            self._values[layer].index_copy_(2,index,v)
            out = self._attend(layer, q)
            out = out.transpose(1,2).contiguous().view(batch,1,self.width)
            out = block.attn.resid_dropout(block.attn.out_proj(out))
            h = out + self._joined_tail(layer, mlp_input) + h
        logits = self.model.lm_head(self.model.transformer.ln_f(h))[:,0]
        self._last_logits = logits
        self._decode_logits = logits
        choice = logits.index_select(-1,self.allowed_ids).argmax(dim=-1)
        token = self.allowed_ids.index_select(0,choice).view(batch,1)
        self._tokens.index_copy_(1,self._counter.view(1),token)
        self._input.copy_(token)
        self._position.add_(1)
        self._counter.add_(1)
