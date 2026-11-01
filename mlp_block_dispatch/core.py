"""Block-local phase selection; original MLP/Linear modules remain intact."""
import ast
import inspect
from pathlib import Path
import textwrap
from types import MethodType

from mlp_native_decode_only.core import ROUTES


def reviewed_forward(function, class_name):
    reference = Path(__file__).resolve().parents[1] / 'progen2/models/progen/modeling_progen.py'
    tree = ast.parse(reference.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    expected = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    actual = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    if ast.dump(actual) != ast.dump(expected):
        raise ValueError(class_name + '.forward differs from reviewed upstream')
    return actual


def block_forward(function):
    node = reviewed_forward(function, 'ProGenBlock')
    matches = [n for n in node.body if isinstance(n, ast.Assign)
               and ast.unparse(n.value) == 'self.mlp(hidden_states)']
    if len(matches) != 1:
        raise ValueError('Expected one direct MLP call')
    # Prefill short-circuits at layer_past: no helper, wrapper, phase context,
    # Linear routing, or parameter inspection. Decode checks the actual LN output.
    replacement = ast.parse('''
if (layer_past is not None and len(layer_past) == 2
        and layer_past[0].shape[-2] > 0
        and hidden_states.dim() == 3 and hidden_states.shape[1] == 1
        and hidden_states.shape[0] in (1, 4, 8)
        and hidden_states.is_cuda and str(hidden_states.dtype) == 'torch.float32'
        and hidden_states.device == self._mlp_native_device
        and hidden_states.shape[-1] == self._mlp_native_width
        and hidden_states.is_contiguous()):
    feed_forward_hidden_states = self._mlp_decode(hidden_states)
else:
    feed_forward_hidden_states = self.mlp(hidden_states)
''').body[0]
    node.body[node.body.index(matches[0])] = replacement
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = dict(function.__globals__)
    exec(compile(module, '<mlp-block-dispatch>', 'exec'), namespace)
    return namespace[function.__name__]


def bind_mlp(mlp, native, mode):
    """All binding/setup happens once. C retains native forward validation/map."""
    reviewed_forward(type(mlp).forward, 'ProGenMLP')
    act, dropout = mlp.act, mlp.dropout
    if mode == 'C':
        plans = [native.LinearPlan(getattr(mlp, role).weight,
                                  getattr(mlp, role).bias, ROUTES[role]) for role in ROUTES]
        fc_in, fc_out = (plan.forward for plan in plans)
    elif mode == 'B':
        # Same block branch and prebound call structure, but original ATen Linear.
        fc_in, fc_out = mlp.fc_in, mlp.fc_out
    else:
        raise ValueError('Expected B (ATen dispatch control) or C (native)')

    def decode(hidden_states):
        return dropout(fc_out(act(fc_in(hidden_states))))
    return decode


def install(model, native, mode='C'):
    blocks = list(model.transformer.h)
    if len(blocks) != 27 or model.training:
        raise ValueError('Expected 27 eval-mode ProGen blocks')
    # Validate all source contracts before modifying any block.
    compiled = []
    for block in blocks:
        if '_mlp_decode' in vars(block):
            raise ValueError('Block dispatch already installed')
        if block.training or block.mlp.training:
            raise ValueError('Inference-only installer requires eval modules')
        compiled.append(block_forward(type(block).forward))
        reviewed_forward(type(block.mlp).forward, 'ProGenMLP')
    executors = [bind_mlp(block.mlp, native, mode) for block in blocks]
    for block, forward, execute in zip(blocks, compiled, executors):
        block._mlp_decode = execute
        block._mlp_native_device = block.mlp.fc_in.weight.device
        block._mlp_native_width = block.mlp.fc_in.weight.shape[1]
        block.forward = MethodType(forward, block)
    return len(blocks)
