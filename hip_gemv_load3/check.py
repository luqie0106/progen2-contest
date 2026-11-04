"""CPU-only checks: HIP GEMV routes only B4, Joined split covers all 10752 rows, configs exist."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = (ROOT / 'hip_gemv_load3/solution.py').read_text()
    tree = ast.parse(source)
    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            target, value = n.targets[0], ast.literal_eval(n.value)
            if isinstance(target, ast.Tuple):
                consts.update(zip((t.id for t in target.elts), value))
            elif isinstance(target, ast.Name):
                consts[target.id] = value
    assert consts['HIP_BATCH'] == 4
    hip = (ROOT / 'hip_gemv/gemv.hip').read_text()
    cases = {int(c) for c in re.findall(r'case (\d\d): launch', hip)}
    for name in ('JOINED', 'FC_OUT', 'OUT_PROJ'):
        assert consts[name] in cases, name
    joined, fc, out = consts['JOINED'], consts['FC_OUT'], consts['OUT_PROJ']
    # Column counts must divide each N exactly; Joined split at 4608 keeps both slices whole.
    assert 4608 % (joined % 10) == 0 and 6144 % (joined % 10) == 0 and 1536 % (fc % 10) == 0 and 1536 % (out % 10) == 0
    assert 'w[:4608]' in source and 'w[4608:]' in source
    assert source.count('if x.shape[0] != HIP_BATCH') == 3
    assert "'hip_gemv/gemv.hip'" in (ROOT / 'hip_gemv_load3/run.py').read_text()
    assert '{2: 1}, (2,)' in (ROOT / 'hip_gemv_load3/run.py').read_text()
    print('HIP GEMV Load3-only routing, configs and Joined row split: PASS')


if __name__ == '__main__':
    main()
