"""Opt-in compiled residual/next-LayerNorm on the existing decode graph."""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap

from cross_module_gemm.solution import Solution as Control
from cross_module_gemm.core import CONTROL_SHA256
from full_step_graph.solution import Solution as GraphControl
from compiled_decode_tail.probe import tail


def make_step():
    fn = GraphControl._step
    if hashlib.sha256(Path(inspect.getsourcefile(fn)).read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError('Full-step control changed; re-audit decode expressions')
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    replacements = {
        'x = block.ln_1(h)': 'if layer == 0:\n    x = block.ln_1(h)',
        'qkv = block.attn.qkv_proj(x)': 'qkv, mlp_input = self._joined_projection(layer, x)',
        'h = out + block._mlp_decode(x) + h': (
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
            source = ast.unparse(node)
            if source in replacements:
                if source in self.seen:
                    raise ValueError('Duplicate decode expression: ' + source)
                self.seen.add(source)
                return ast.parse(replacements[source]).body
            return self.generic_visit(node)
    rewrite = Rewrite()
    tree = rewrite.visit(tree)
    if rewrite.seen != set(replacements):
        raise ValueError('Expected decode expressions changed')
    namespace = dict(fn.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<compiled-tail-step>', 'exec'), namespace)
    return namespace[fn.__name__]


class Solution(Control):
    team_name = 'compiled_decode_tail_experiment'
    _step = make_step()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import torch
        self._compiled_tail = torch.compile(tail, backend='inductor', fullgraph=True, dynamic=False)

    @property
    def metadata(self):
        return dict(super().metadata, compiled_residual_next_layernorm=True,
                    numerical_acceptance='PENDING_FULL_TOKEN_AND_GRAPH_CHECK')
