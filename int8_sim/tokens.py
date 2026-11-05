"""Numerical feasibility only: simulated INT8 weight storage on the accepted integration, four-load Tokens.

Quantizes the Load1/2/3 Joined, fc_out and out_proj weights from their FP32 originals to INT8 with
one scale per GROUP consecutive K values. Scales are rounded up to 4 significant bits, so every
dequantized value q * s (|q| <= 127) is exactly an FP16 number; it is written in place into the
accepted tiled FP16 buffers. An INT8 kernel computing float(q) * s therefore sees bit-identical
weights, so these Tokens predict its Tokens. Same Graphs, same kernels; no timing claim.
Variant 'fp16' restores the accepted weights and must reproduce 100% (harness sanity check).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
VARIANTS = ('fp16', 6144, 128, 64, 32)  # 6144 caps at K: one scale per output row


def fake_int8(torch, w32, group):
    n, k = w32.shape
    group = min(group, k)
    g = w32.double().reshape(n, k // group, group)
    amax = g.abs().amax(-1, keepdim=True)
    mantissa, exponent = torch.frexp(amax / 127)
    scale = torch.ldexp(torch.ceil(mantissa * 16) / 16, exponent)
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)
    q = torch.round(g / scale).clamp(-127, 127)
    w = (q * scale).reshape(n, k)
    half = w.half()
    if not torch.equal(half.double(), w):
        raise ValueError('Dequantized INT8 value not exact in FP16; simulation would not match a kernel')
    return half, float((w - w32.double()).abs().max())


def targets(model):
    """(tiled FP16 buffer, FP32 original) pairs; buffers are shared by Load1/2/3 routes."""
    pairs = []
    for layer, block in enumerate(model.blocks):
        joined = model._joined_weights[layer]
        pairs += [(model._tiled_q[layer], joined[:4608]), (model._tiled_mlp[layer], joined[4608:]),
                  (model._fixed_fc_out[layer].tiled, block.mlp.fc_out.weight),
                  (model._half_out[layer].tiled, block.attn.out_proj.weight)]
    return pairs


def main(out):
    import public_test as contest
    contest.configure_runtime()
    import torch
    sys.path.insert(0, str(ROOT / 'submission'))
    from submission.solution import Solution
    from hip_gemv.runtime import tile_weight
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    model = Solution(ROOT / 'progen2/checkpoints/progen2-medium', ROOT / 'progen2/tokenizer.json', 'cuda:0')
    pairs = targets(model)
    with torch.inference_mode():
        for tiled, w32 in pairs:
            if not torch.equal(tile_weight(w32.half(), 64).view(tiled.shape), tiled):
                raise ValueError('Accepted tiled buffer is not the RNE FP16 of its FP32 original')
    result = dict(variants={})
    for variant in VARIANTS:
        worst = 0.0
        with torch.inference_mode():
            for tiled, w32 in pairs:
                if variant == 'fp16':
                    half, err = w32.half(), float((w32.half().double() - w32.double()).abs().max())
                else:
                    half, err = fake_int8(torch, w32, variant)
                tiled.copy_(tile_weight(half, 64).view(tiled.shape))
                worst = max(worst, err)
            torch.cuda.synchronize()
        loads = {}
        torch.set_grad_enabled(False)
        for case in cases:
            model.reset()
            model.generate(case['warmup_prefixes'], case['new_tokens'])
            model.reset()
            got = model.generate(case['prefixes'], case['new_tokens'])
            torch.cuda.synchronize()
            ref = case['reference_outputs']
            same = sum(a == b for g, r in zip(got, ref) for a, b in zip(g, r))
            total = sum(len(r) for r in ref)
            first = next((i for g, r in zip(got, ref) for i, (a, b) in enumerate(zip(g, r)) if a != b), None)
            loads[case['id']] = dict(same=same, total=total, exact=got == ref, first_mismatch=first)
        result['variants'][str(variant)] = dict(max_abs_weight_error=worst, loads=loads)
        print('VARIANT', variant, 'max_abs_err %.2e' % worst,
              ' '.join('%s=%d/%d' % (k[:5], v['same'], v['total']) for k, v in loads.items()),
              'ALL_EXACT' if all(v['exact'] for v in loads.values()) else 'MISMATCH', flush=True)
        if variant == 'fp16' and not all(v['exact'] for v in loads.values()):
            raise ValueError('Harness sanity check failed: accepted FP16 weights do not reproduce references')
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('INT8_SIM_JSON', out)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
