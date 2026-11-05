"""CPU-only checks: tiled configs are compiled and divide every routed N/K; fc_out untouched."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SHAPES = dict(TILED_JOINED=((4608, 1536), (6144, 1536)),)
BK_SHAPES = dict(BK_FC_OUT=((1536, 6144),), BK_OUT_PROJ=((1536, 1536),))


def main():
    source = (ROOT / 'hip_gemv_load2/solution.py').read_text()
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    hip = (ROOT / 'hip_gemv/gemv.hip').read_text()
    tl_m = re.search(r'#define TL_M\(MM, CWW\) (.*)', hip).group(1)
    combos = {tuple(map(int, c)) for c in re.findall(r'TL\(MM, CWW, (\d+), (\d+)\)', tl_m)}
    compiled = {(int(m), int(cw)) for m, cw in re.findall(r'TL_M\((\d+), (\d+)\)', hip.split(tl_m, 1)[1])}
    for name, shapes in SHAPES.items():
        assert set(consts[name]) == {4, 8}, name
        for m, (cw, cols, ks) in consts[name].items():
            assert cw == consts['CW'] and (m, cw) in compiled and (cols, ks) in combos, (name, m)
            for n, k in shapes:
                assert n % (cw * cols) == 0 and k % (8 * (64 // cw) * ks) == 0, (name, m, n, k)
    bk = {tuple(map(int, c)) for c in re.findall(r'BK\((\d+), (\d+), (\d+)\)', hip.split('#define BK', 1)[1])}
    for name, shapes in BK_SHAPES.items():
        assert set(consts[name]) == {4, 8}, name
        for m, (ks, bs) in consts[name].items():
            assert (m, ks, bs) in bk, (name, m)
            for n, k in shapes:
                assert n % 64 == 0 and k % (8 * ks * bs) == 0 and n // 64 <= 4096 and bs * m * n <= 1 << 20
    assert 'raise ValueError' in source and 'from hip_gemv_load3.solution import Solution as Accepted' in source
    # Fused GELU entry exists exactly for the Joined MLP (cw 64, cols 1) ksplit of each batch.
    for m, (cw, cols, ks) in consts['TILED_JOINED'].items():
        assert cw == 64 and cols == 1 and 'm == %d && ksplit == %d' % (m, ks) in hip, ('gelu', m)
    assert source.count('gemv_tiled_gelu(') == 1 and "parts['fc_out'](x)" in source
    print('Tiled HIP GEMV B4/B8 Joined/out_proj routing and configs: PASS')


if __name__ == '__main__':
    main()
