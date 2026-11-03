"""Independent diagnostic path; inherited cross-module decode and graph unchanged."""
from cross_module_gemm.solution import Solution as Control

class Solution(Control):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing = False
        self.capture_before = 0
        self.originals = [b.mlp.forward for b in self.blocks]
        self.compiled = None

    def enable_compile(self):
        import torch
        import torch.nn.functional as F
        # Keep the existing custom Triton GELU outside Inductor. Both GEMMs use
        # one shared callable; their fixed input/output shapes specialize it.
        def linear(x, weight, bias):
            return F.linear(x, weight, bias)
        compiled_linear = torch.compile(linear, backend='inductor', fullgraph=True,
                                        dynamic=False)
        self.compiled = []
        for block in self.blocks:
            mlp = block.mlp
            def execute(x, mlp=mlp):
                x = compiled_linear(x, mlp.fc_in.weight, mlp.fc_in.bias)
                x = mlp.act(x)
                x = compiled_linear(x, mlp.fc_out.weight, mlp.fc_out.bias)
                return mlp.dropout(x)
            self.compiled.append(execute)
        for block, eager, compiled in zip(self.blocks, self.originals, self.compiled):
            def route(x, eager=eager, compiled=compiled):
                return compiled(x) if tuple(x.shape[:2]) == (4, 512) else eager(x)
            block.mlp.forward = route

    def generate(self, prefixes, max_new_tokens):
        import torch
        import time
        torch.cuda.synchronize(self.device)
        host_start = time.perf_counter()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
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
            if self.timing and self._capture_count != self.capture_before:
                raise RuntimeError("Capture occurred in measured request; warm up first")
            events[0].record()
            self._clean = False
            current = torch.tensor(encoded,dtype=torch.long,device=self.device)
            # Real prefill of the current request, inside generate and its timer.
            events[1].record()
            with self._math():
                result = self.model(input_ids=current,use_cache=True,output_attentions=False,
                                    output_hidden_states=False,return_dict=True)
            events[2].record()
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
            events[3].record()
            if self.decode_mode=='graph':
                for _ in range(count-1):self._graph.replay()
                self._last_replays = count-1
                if count>1:self._last_logits = self._decode_logits
            else:
                with self._math():
                    for _ in range(count-1):self._step()
            events[4].record()
            self._request = dict(batch=batch,prefix=length,generated=count)
            tokens = self._tokens[:,:count].cpu().tolist()
        torch.cuda.synchronize(self.device)
        self.last_timing = dict(host_ms=(time.perf_counter()-host_start)*1000, prefill_ms=events[1].elapsed_time(events[2]), decode_ms=events[3].elapsed_time(events[4]), other_device_ms=events[0].elapsed_time(events[1])+events[2].elapsed_time(events[3]), device_span_ms=events[0].elapsed_time(events[4]))
        return [''.join(self._output_chars[int(t)] for t in row) for row in tokens]

