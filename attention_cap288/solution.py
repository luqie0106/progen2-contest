"""Current integration with fused attention only at KV capacity 288."""
import ast
import inspect
import textwrap

from graph_dataflow_compiled_tail import solution as combined
from joined_inductor_dataflow_tail.solution import Solution as Control
from attention_cap288.kernel import attention


def dispatched_step():
    # Reuse the current integration's own step generator, adding only the
    # attention expression to its existing compiled-tail substitutions.
    tree = ast.parse(textwrap.dedent(inspect.getsource(combined.combined_step)))
    key = ('out = F.scaled_dot_product_attention(q, self._keys[layer], self._values[layer], '
           'attn_mask=self._visible.view(1, 1, 1, -1), dropout_p=0.0, '
           'is_causal=False, scale=self.scales[layer])')
    replacement = ('out = self._attention_fn(q, self._keys[layer], '
                   'self._values[layer], self._visible, self.scales[layer])')
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'changes' for t in node.targets):
            node.value.keys.append(ast.Constant(key))
            node.value.values.append(ast.Constant(replacement))
            break
    else:
        raise ValueError('Current integration step generator changed')
    namespace = dict(combined.combined_step.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<cap288-step-generator>', 'exec'), namespace)
    return namespace['combined_step']()


def fused_attention(q, k, v, visible, scale):
    return attention(q, k, v, visible, scale=scale)


class Solution(Control):
    team_name = 'cap288_attention_current_integration'
    _fused_step = dispatched_step()

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        self._attention_fn = fused_attention
        self._step = self._fused_step if capacity == 288 else Control._step.__get__(self, type(self))

    @property
    def metadata(self):
        key = getattr(self, '_key', None)
        return dict(super().metadata, attention_cap288_dispatch=True,
                    attention_route=('unallocated' if key is None else 'fused' if key[1] == 288 else 'math'),
                    numerical_acceptance='PENDING_FULL_TOKEN_GATE')
