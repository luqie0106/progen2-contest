"""Frozen combined integration with capacity-288 decode attention dispatch."""
import ast
import inspect
import textwrap

from graph_dataflow_fusion.solution import Solution as Dataflow
from graph_dataflow_compiled_tail.solution import Solution as Control
from attention_cap288.kernel import attention


def dispatched_step():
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
        'out = F.scaled_dot_product_attention(q, self._keys[layer], self._values[layer], attn_mask=self._visible.view(1, 1, 1, -1), dropout_p=0.0, is_causal=False, scale=self.scales[layer])':
            'out = self._attention_fn(q, self._keys[layer], self._values[layer], self._visible, self.scales[layer])',
    }
    class Rewrite(ast.NodeTransformer):
        seen = set()
        def visit_Assign(self, node):
            key = ast.unparse(node)
            if key in changes:
                if key in self.seen:
                    raise ValueError('Duplicate decode expression: ' + key)
                self.seen.add(key)
                return ast.parse(changes[key]).body
            return self.generic_visit(node)
    rewrite = Rewrite()
    tree = rewrite.visit(tree)
    if rewrite.seen != set(changes):
        raise ValueError('Unexpected integration decode expressions')
    namespace = dict(fn.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<cap288-dispatch-step>', 'exec'), namespace)
    return namespace[fn.__name__]


def fused_attention(q, k, v, visible, scale):
    return attention(q, k, v, visible, scale=scale)


class Solution(Control):
    team_name = 'fp32_attention_cap288_direct_fallback'
    _fused_step = dispatched_step()

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        # Select the full step before capture. Other capacities execute the exact
        # inherited control step, including its original SDPA call site.
        self._attention_fn = fused_attention
        self._step = self._fused_step if capacity == 288 else Control._step.__get__(self, type(self))

    @property
    def metadata(self):
        key = getattr(self, '_key', None)
        return dict(super().metadata, attention_cap288_dispatch=True, direct_control_fallback=True,
                    attention_route=('unallocated' if key is None else 'fused' if key[1] == 288 else 'math'),
                    numerical_acceptance='PENDING_FULL_TOKEN_GATE')
