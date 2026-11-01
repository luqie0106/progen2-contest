"""Build a separately named store-only clone; never edit the original kernel."""
import ast
import copy
from pathlib import Path

CAPTURE_ARGS = ('CAP_U', 'CAP_S', 'CAP_M', 'CAP_E', 'CAP_L', 'CAP_N', 'CAP_A')


def parse_statements(text):
    return ast.parse(text).body


def original_function(text):
    return next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == '_prefill')


def build(text):
    original = original_function(text)
    clone = copy.deepcopy(original)
    clone.name = '_prefill_capture'
    clone.args.args += [ast.arg(arg=name) for name in CAPTURE_ARGS]
    loop = next(n for n in clone.body if isinstance(n, ast.For))
    index = clone.body.index(loop)
    clone.body[index:index] = parse_statements('''
_capture_predicate = (bh == 10) & (block == 0)
_capture_rows = tl.arange(0, BM)
_capture_offsets = _capture_rows[:, None] * BN + columns[None, :]
_capture_wide_offsets = _capture_rows[:, None] * DP + dims[None, :]
''')
    replacements = []
    for node in loop.body:
        if (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'scores'
                and isinstance(node.value, ast.BinOp) and isinstance(node.value.left, ast.Call)
                and ast.unparse(node.value.left.func) == 'tl.dot'):
            raw = copy.deepcopy(node.value.left)
            replacements.append(ast.Assign(targets=[ast.Name(id='_capture_raw', ctx=ast.Store())], value=raw))
            node.value.left = ast.Name(id='_capture_raw', ctx=ast.Load())
            replacements.append(node)
            replacements += parse_statements('tl.store(CAP_U + _capture_offsets, _capture_raw, _capture_predicate)')
            continue
        replacements.append(node)
        if isinstance(node, ast.Assign):
            target = ast.unparse(node.targets[0])
            value = ast.unparse(node.value)
            store = None
            if target == 'scores' and value.startswith('tl.where('):
                store = 'tl.store(CAP_S + _capture_offsets, scores, _capture_predicate)'
            elif target == 'next_max' and value.startswith('tl.where('):
                store = 'tl.store(CAP_M + _capture_rows, next_max, _capture_predicate)'
            elif target == 'probabilities':
                store = 'tl.store(CAP_E + _capture_offsets, probabilities, _capture_predicate)'
            elif target == 'alpha':
                store = 'tl.store(CAP_A + _capture_rows, alpha, _capture_predicate)'
            if store:
                replacements += parse_statements(store)
    loop.body = replacements
    index = clone.body.index(loop)
    clone.body[index + 1:index + 1] = parse_statements('''
tl.store(CAP_L + _capture_rows, denominator, _capture_predicate)
tl.store(CAP_N + _capture_wide_offsets, acc, _capture_predicate)
''')
    ast.fix_missing_locations(clone)
    verify(original, clone)
    return '"""DIAGNOSTIC ONLY: original arithmetic plus named stores; not an integration."""\nimport torch\nimport triton\nimport triton.language as tl\n\n' + ast.unparse(clone) + '\n\n' + TREE_AND_LAUNCH


def verify(original, captured):
    restored = copy.deepcopy(captured)
    restored.name = original.name
    restored.args.args = restored.args.args[:-len(CAPTURE_ARGS)]
    raw = next(n.value for n in ast.walk(restored) if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) == '_capture_raw')
    class Strip(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.unparse(node.targets[0]).startswith('_capture_'):
                return None
            if (ast.unparse(node.targets[0]) == 'scores' and isinstance(node.value, ast.BinOp)
                    and isinstance(node.value.left, ast.Name) and node.value.left.id == '_capture_raw'):
                node.value.left = copy.deepcopy(raw)
            return self.generic_visit(node)
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'tl.store':
                if ast.unparse(node.value.args[0]).startswith('CAP_'):
                    return None
            return self.generic_visit(node)
    restored = Strip().visit(restored)
    assert ast.dump(restored, include_attributes=False) == ast.dump(original, include_attributes=False), 'Capture changed original arithmetic AST'


TREE_AND_LAUNCH = '''@triton.jit
def _tree_qk(Q, K, U, S,
             qh: tl.constexpr, qm: tl.constexpr, qd: tl.constexpr,
             kh: tl.constexpr, kn: tl.constexpr, kd: tl.constexpr,
             SCALE: tl.constexpr):
    dims = tl.arange(0, 128)
    keys = tl.arange(0, 32)
    k = tl.load(K + 10 * kh + keys[:, None] * kn + dims[None, :] * kd,
                dims[None, :] < 96, 0.0)
    for row in range(0, 16):
        q = tl.load(Q + 10 * qh + row * qm + dims * qd, dims < 96, 0.0)
        raw = tl.sum(k * q[None, :], axis=1)
        tl.store(U + row * 32 + keys, raw)
        tl.store(S + row * 32 + keys, raw * SCALE)


OPTIONS = dict(num_warps=4, num_stages=1, enable_fp_fusion=False,
               allow_flush_denorm=False, reorder_instr=0)


def launch_capture(q, k, v, out, captures, scale):
    assert tuple(q.shape) == tuple(k.shape) == tuple(v.shape) == (1, 16, 32, 96)
    return _prefill_capture[(2, 16)](
        q, k, v, out, *q.stride(), *k.stride(), *v.stride(),
        16, 32, scale, False, 16, 32, 128,
        *(captures[name] for name in ('U', 'S', 'M', 'E', 'L', 'N', 'A')), **OPTIONS)


def launch_tree(q, k, raw, scores, scale):
    assert tuple(raw.shape) == tuple(scores.shape) == (16, 32)
    return _tree_qk[(1,)](q, k, raw, scores, q.stride(1), q.stride(2), q.stride(3),
                          k.stride(1), k.stride(2), k.stride(3), scale, **OPTIONS)
'''


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as stream:
        stream.write(build(args.original.read_text()))
