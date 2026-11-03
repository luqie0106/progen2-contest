"""Only the two reviewed decode expressions change; no inference fallback."""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap

CONTROL_SHA256 = "eb3eb2a5d9c8272659f8d00422229887603ea40724c02d1941228c32e50027e7"


def joined_step(function, bucketed=False):
    source = Path(inspect.getsourcefile(function))
    if hashlib.sha256(source.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError('Full-step control changed; repeat dependency audit')
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    class Rewrite(ast.NodeTransformer):
        projection = 0
        tail = 0
        def visit_Assign(self, node):
            if ast.unparse(node) == 'qkv = block.attn.qkv_proj(x)':
                self.projection += 1
                return ast.parse('qkv, mlp_input = self._joined_projection(layer, x)').body[0]
            return self.generic_visit(node)
        def visit_Call(self, node):
            if bucketed and ast.unparse(node).startswith('F.scaled_dot_product_attention('):
                node.args[1] = ast.parse('self._keys[layer][:, :, :self._active_capacity]', mode='eval').body
                node.args[2] = ast.parse('self._values[layer][:, :, :self._active_capacity]', mode='eval').body
                for keyword in node.keywords:
                    if keyword.arg == 'attn_mask':
                        keyword.value = ast.parse('self._visible[:self._active_capacity].view(1, 1, 1, -1)', mode='eval').body
            if ast.unparse(node) == 'block._mlp_decode(x)':
                self.tail += 1
                return ast.parse('self._joined_tail(layer, mlp_input)', mode='eval').body
            return self.generic_visit(node)
    rewrite = Rewrite()
    tree = rewrite.visit(tree)
    if (rewrite.projection, rewrite.tail) != (1, 1):
        raise ValueError('Expected exactly one QKV expression and one MLP expression')
    namespace = dict(function.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<cross-module-gemm-step>', 'exec'), namespace)
    return namespace[function.__name__]


def original_mlp_parts(block):
    execute = block._mlp_decode
    cells = dict(zip(execute.__code__.co_freevars,
                     (cell.cell_contents for cell in execute.__closure__)))
    parts = {key: cells[key] for key in ('fc_in', 'act', 'fc_out', 'dropout')}
    for role in ('fc_in', 'fc_out'):
        method = parts[role]
        if method.__name__ != 'forward' or type(method.__self__).__name__ != 'LinearPlan':
            raise ValueError('Expected frozen native LinearPlan: ' + role)
    return parts


def project(x, weight, bias, width):
    from torch.nn import functional as F
    joined = F.linear(x, weight)
    return joined[..., :3*width], joined[..., 3*width:] + bias
