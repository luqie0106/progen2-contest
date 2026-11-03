"""Private B4 integrated decode Graphs for a bounded same-device Stream probe."""
import copy
from types import SimpleNamespace


def linear(x, weight, bias=None):
    from torch.nn import functional as F
    return F.linear(x, weight, bias)


class Projection:
    def __init__(self, original, compiled):
        self.weight, self.bias = original.weight, original.bias
        self.compiled = compiled

    def __call__(self, x):
        return self.compiled(x, self.weight, self.bias)


def private_group(control, compiled):
    """Share read-only weights, allocate private mutable state and rocBLAS plans."""
    from multi_token_verification.solution import Control
    from mlp_native_decode_only.core import ROUTES

    worker = copy.copy(control)
    worker.model = SimpleNamespace(transformer=control.model.transformer,
                                  lm_head=Projection(control.model.lm_head, compiled))
    worker.blocks = [SimpleNamespace(
        ln_1=block.ln_1,
        attn=SimpleNamespace(resid_dropout=block.attn.resid_dropout,
                             out_proj=Projection(block.attn.out_proj, compiled)))
        for block in control.blocks]
    worker._compiled_linear = compiled
    worker._joined_parts = []
    worker._private_plans = []
    for layer, (block, parts) in enumerate(zip(control.blocks, control._joined_parts)):
        original = block.mlp.fc_out
        plan_type = type(parts['fc_out'].__self__)
        if plan_type.__name__ != 'LinearPlan':
            raise ValueError('Expected the integrated native fc_out plan')
        arguments = (original.weight, original.bias, {4: ROUTES['fc_out'][4]})
        try:
            plan = (plan_type(*arguments, worker._private_plans[0]) if worker._private_plans
                    else plan_type(*arguments))
        except RuntimeError as error:
            raise RuntimeError('Private fc_out plan initialization failed at layer %d' % layer) from error
        worker._private_plans.append(plan)
        worker._joined_parts.append(dict(parts, fc_out=plan.forward))
    worker._key = None
    worker._graph = None
    worker._capture_count = 0
    # Dispatch through the current integration, including its capacity-288
    # Triton attention. This replaces any copied instance-bound _step method.
    Control._allocate(worker, 4, 288)
    return worker


def restore(worker, seed, rows, length):
    worker._clear()
    for layer, (key, value) in enumerate(seed['kv']):
        worker._keys[layer][:, :, :length].copy_(key[rows])
        worker._values[layer][:, :, :length].copy_(value[rows])
    first = seed['first'][rows]
    worker._input.copy_(first.view(len(first), 1))
    worker._tokens[:, 0].copy_(first)
    worker._visible[:length].fill_(True)
    worker._position.fill_(length)
    worker._counter.fill_(1)


def capture(worker, stream, seed, rows, length, torch):
    stream.wait_stream(torch.cuda.current_stream(worker.device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            restore(worker, seed, rows, length)
            worker._step()
    torch.cuda.synchronize(worker.device)
    restore(worker, seed, rows, length)
    torch.cuda.synchronize(worker.device)
    graph = torch.cuda.CUDAGraph()
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.graph(graph, stream=stream, pool=pool):
        worker._step()
    torch.cuda.synchronize(worker.device)
    worker._graph = graph
    return pool


def state_pointers(worker):
    return [tensor.data_ptr() for tensor in (
        *worker._keys, *worker._values, worker._input, worker._tokens,
        worker._position, worker._counter, worker._visible, worker._decode_logits)]
