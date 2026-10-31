#!/usr/bin/env python3
"""Optional diagnostic-only RoPE scopes; delegates capture to existing profiler.

Same arguments as profile_inference.py. Never use this entry for Benchmark.
"""
from functools import wraps
from types import FunctionType, MethodType
from unittest.mock import patch


def marked(call, record_function):
    @wraps(call)
    def apply(*args, **kwargs):
        with record_function("rope.apply"):
            return call(*args, **kwargs)
    return apply


def mark_forward(bound, record_function):
    function = bound.__func__
    namespace = dict(function.__globals__)
    defaults = dict(function.__kwdefaults__ or {})
    if "_forward" in defaults:
        # The existing SDPA wrapper stores the original bound RoPE forward here.
        defaults["_forward"] = mark_forward(defaults["_forward"], record_function)
    else:
        namespace["apply_rotary_pos_emb"] = marked(namespace["apply_rotary_pos_emb"], record_function)
    clone = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = defaults
    return MethodType(clone, bound.__self__)


def annotate(solution, record_function):
    from models.progen.modeling_progen import ProGenAttention
    for module in solution.model.modules():
        if isinstance(module, ProGenAttention):
            module.forward = mark_forward(module.forward, record_function)


def main():
    import torch
    import profile_inference as profiler
    load_solution = profiler.contest.load_solution
    def load(*args, **kwargs):
        solution = load_solution(*args, **kwargs)
        annotate(solution, torch.profiler.record_function)
        return solution
    with patch.object(profiler.contest, "load_solution", load):
        profiler.main()


if __name__ == "__main__":
    main()
