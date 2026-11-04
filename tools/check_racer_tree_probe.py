#!/usr/bin/env python3
"""Check tree ancestry, masks, row independence and RoPE positions on CPU."""
import sys
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tools.racer_tree_probe_core import prepare_tree, tensors_for_trees, verify


def check_synthetic_forward(trees, tokens, positions, mask):
    from torch.nn import functional as F
    from cross_module_gemm.core import project

    torch.manual_seed(77)
    width = 4
    model = SimpleNamespace(transformer=SimpleNamespace(drop=torch.nn.Identity(),
                              wte=torch.nn.Embedding(20, width), ln_f=torch.nn.Identity()),
                            lm_head=torch.nn.Linear(width, 20))
    mlp = SimpleNamespace(dropout=torch.nn.Identity(), fc_out=torch.nn.Linear(width, width),
                          act=torch.nn.GELU())
    block = SimpleNamespace(ln_1=torch.nn.Identity(),
                            attn=SimpleNamespace(resid_dropout=torch.nn.Identity(), out_proj=torch.nn.Identity()),
                            mlp=mlp)
    angle = torch.arange(64, dtype=torch.float32)[:, None] * torch.tensor([[0.1, 0.1, 0.02, 0.02]])
    solution = SimpleNamespace(sin=angle.sin(), cos=angle.cos(), heads=1, head_width=width, width=width,
        blocks=[block], model=model, scales=[0.5], allowed_ids=torch.arange(20),
        _joined_weights=[torch.randn(4 * width, width)], _joined_biases=[torch.randn(width)])
    prefixes = [[4, 5, 6], [7, 8, 9]]
    keys = [torch.full((2, 1, 42, width), 0.125)]
    values = [torch.full_like(keys[0], 0.125)]

    def rotate(x, indexes):
        paired = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
        return x * solution.cos[indexes] + paired * solution.sin[indexes]

    for row, prefix in enumerate(prefixes):
        h = model.transformer.wte(torch.tensor(prefix))
        qkv, _ = project(h, solution._joined_weights[0], solution._joined_biases[0], width)
        _, v, k = qkv.split(width, -1)
        keys[0][row, 0, :3] = rotate(k, torch.arange(3))
        values[0][row, 0, :3] = v
    actual = verify(solution, tokens, positions, mask, keys, values, 10)
    for row, tree in enumerate(trees):
        for node, chain in enumerate(tree['ancestors']):
            ids = prefixes[row] + [tree['tokens'][i] for i in reversed(chain)]
            h = model.transformer.wte(torch.tensor(ids))
            qkv, mi = project(h, solution._joined_weights[0], solution._joined_biases[0], width)
            q, v, k = qkv.split(width, -1)
            indexes = torch.arange(len(ids))
            q = rotate(q, indexes)[-1:].view(1, 1, 1, width)
            k = rotate(k, indexes).view(1, 1, len(ids), width)
            out = F.scaled_dot_product_attention(q, k, v.view(1, 1, len(ids), width), scale=0.5)
            final = out.view(width) + mlp.fc_out(mlp.act(mi[-1])) + h[-1]
            expected = int(model.lm_head(final).argmax().item())
            assert int(actual[row, node]) == expected


def main():
    first = prepare_tree(1, {1: [2, 3], 2: [4, 5], 3: [6, 7]}, 7, 2)
    assert first['parents'] == [-1, 0, 0, 1, 1, 2]
    assert first['depths'] == [0, 1, 1, 2, 2, 2]
    second = prepare_tree(7, {}, 32, 8)
    tokens, positions, mask = tensors_for_trees([first, second], 3, 10, torch, 'cpu')
    assert tokens.shape == (2, 32) and positions.shape == (2, 32)
    assert positions[0, :6].tolist() == [3, 4, 4, 5, 5, 5]
    assert mask[0, 4].nonzero().flatten().tolist() == [0, 1, 2, 10, 11, 14]
    assert mask[0, 5].nonzero().flatten().tolist() == [0, 1, 2, 10, 12, 15]
    assert mask[1, 0].nonzero().flatten().tolist() == [0, 1, 2, 10]
    assert mask[1, 1].nonzero().flatten().tolist() == [0, 1, 2, 11]
    assert not mask[:, :, 3:10].any()
    check_synthetic_forward([first, second], tokens, positions, mask)
    print('RACER_TREE_MASK=PASS')


if __name__ == '__main__':
    main()
