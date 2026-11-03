"""Joint RoPE direct KV stores with compiled residual/next LayerNorm."""
import ast
import inspect
import textwrap

from graph_dataflow_fusion.solution import Solution as Dataflow
from compiled_decode_tail.probe import tail


def combined_step():
    fn = Dataflow._step
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    changes = {
        'x = block.ln_1(h)': 'if layer == 0:\n    x = block.ln_1(h)',
        'h = out + self._joined_tail(layer, mlp_input) + h': (
            'mlp_out = self._joined_tail(layer, mlp_input)\n'
            'if layer + 1 < len(self.blocks):\n'
            '    ln = self.blocks[layer + 1].ln_1\n'
            '    h, x = self._compiled_tail(out, mlp_out, h, ln.weight, ln.bias, ln.eps)\n'
            'else:\n'
            '    h = out + mlp_out + h'),
    }
    class Rewrite(ast.NodeTransformer):
        seen = set()
        def visit_Assign(self, node):
            key = ast.unparse(node)
            if key in changes:
                if key in self.seen:
                    raise ValueError('Duplicate decode expression: '+key)
                self.seen.add(key)
                return ast.parse(changes[key]).body
            return self.generic_visit(node)
    transform = Rewrite()
    tree = transform.visit(tree)
    if transform.seen != set(changes):
        raise ValueError('Dataflow decode expressions differ from audited boundary')
    namespace = dict(fn.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<dataflow-compiled-tail-step>', 'exec'), namespace)
    return namespace[fn.__name__]


class CompileSession:
    """Record Inductor backend invocations around existing benchmark calls."""
    def __init__(self):
        import torch
        # Same PyTorch 2.4.1 mode adapter as torch.compile(backend='inductor').
        self.delegate = torch._TorchCompileInductorWrapper('default', None, False)
        self.events = []
        self.call_context = None

    def backend(self, graph, inputs):
        event = {'is_recompile': None, 'duration_s': None,
                 'call_context': dict(self.call_context) if self.call_context else None}
        self.events.append(event)
        return self.delegate(graph, inputs)

    def observation(self):
        return {'backend_invocations': len(self.events), 'graph_breaks': None, 'compiler_entrypoints': 1}


class Solution(Dataflow):
    team_name = 'graph_dataflow_compiled_tail'
    _step = combined_step()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self.compile_session = CompileSession()
        self._compiled_tail = torch.compile(tail, backend=self.compile_session.backend,
                                            fullgraph=True, dynamic=False)

    @property
    def metadata(self):
        return dict(super().metadata, compiled_residual_next_layernorm=True,
                    combination='rope-direct-kv-plus-compiled-tail',
                    numerical_acceptance='PENDING_COMBINATION_VALIDATION')
