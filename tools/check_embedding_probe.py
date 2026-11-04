#!/usr/bin/env python3
"""Simulate prompt-mean placeholder staging and strict target rollback."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.adaptive import limit_plan
from multi_token_verification.lookup import commit_rows


def predict(context, row):
    return (sum((i + 1) * token for i, token in enumerate(context[-5:])) + row) % 7


def check_real_staging():
    import ast
    import copy
    from types import SimpleNamespace as NS
    import torch
    # Loading the full integration on Windows triggers its LF source-identity
    # guard. Compile the actual method alone so this CPU test remains valid.
    source = (Path(__file__).resolve().parents[1] / 'multi_token_verification/batched.py').read_text()
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Solution')
    method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_verify_rows')
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<verify_rows>', 'exec'), namespace)
    verify = namespace['_verify_rows']

    torch.manual_seed(19)
    width, capacity, batch = 2, 16, 4
    wte = torch.nn.Embedding(12, width)
    lm_head = torch.nn.Linear(width, 7)
    identity = torch.nn.Identity()
    model = NS(transformer=NS(wte=wte, drop=identity, ln_f=identity), lm_head=lm_head)
    block = NS(ln_1=identity, attn=NS(resid_dropout=identity, out_proj=identity),
               mlp=NS(dropout=identity, fc_out=identity, act=identity))
    obj = NS(heads=1, head_width=width, width=width, max_len=capacity,
             device=torch.device('cpu'), sin=torch.zeros(capacity, width),
             cos=torch.ones(capacity, width), blocks=[block], scales=[2**-0.5],
             model=model, allowed_ids=torch.arange(7),
             _joined_weights=[torch.randn(4 * width, width)], _joined_biases=[torch.zeros(width)],
             _row_keys=[torch.randn(batch, 1, capacity, width)],
             _row_values=[torch.randn(batch, 1, capacity, width)])
    base = copy.copy(obj)
    base._row_keys = [x.clone() for x in obj._row_keys]
    base._row_values = [x.clone() for x in obj._row_values]
    positions = torch.tensor([3, 4, 5, 6])
    pending = torch.tensor([[1, 0], [2, 0], [3, 0], [4, 0]])
    embedded = wte(pending)
    embedded[:, 1] = torch.randn(batch, width)
    draft = verify(obj, pending, positions, torch.full((batch,), 2), embedded=embedded)
    target = torch.cat([pending[:, :1], draft, torch.zeros((batch, 2), dtype=torch.long)], dim=1)
    sizes = torch.full((batch,), 3)
    with_staging = verify(obj, target, positions, sizes)
    without_staging = verify(base, target, positions, sizes)
    assert torch.equal(with_staging, without_staging)
    for a, b in zip(obj._row_keys + obj._row_values, base._row_keys + base._row_values):
        assert torch.equal(a, b)


def main():
    check_real_staging()
    rejected = False
    for batch in (1, 4, 8):
        for count in (17, 64):
            length = 8
            prompts = [[(i + row) % 7 for i in range(length)] for row in range(batch)]
            reference = [list(p) for p in prompts]
            for row in range(batch):
                for _ in range(count):
                    reference[row].append(predict(reference[row], row))
            histories = [p + [predict(p, row)] for row, p in enumerate(prompts)]
            kv = [p + [None] * (count + 8) for p in prompts]
            while any(len(h) - length < count for h in histories):
                active = [len(h) - length < count for h in histories]
                proposals = []
                for index, (history, live) in enumerate(zip(histories, active)):
                    if not live:
                        proposals.append([])
                        continue
                    pos = len(history) - 1
                    kv[index][pos:pos + 2] = [history[-1], -1]
                    first = predict(history, index)
                    # -1 represents a virtual, non-token embedding.
                    second = predict(history + [-1], index)
                    proposals.append([first, second][:min(2, count - (len(history) - length) - 1)])
                plan = limit_plan(histories, dict(active=active, candidates=proposals,
                                  positions=[len(h) - 1 for h in histories]), [2] * batch)
                predictions = []
                for index, inputs in enumerate(plan['inputs']):
                    pos = plan['positions'][index]
                    kv[index][pos:pos + len(inputs)] = inputs
                    predictions.append([predict(kv[index][:pos + j + 1], index)
                                        for j in range(len(inputs))])
                rows = commit_rows(histories, plan, predictions, length)
                for index, row in enumerate(rows):
                    rejected |= row['active'] and row['accepted'] < row['candidates']
                    assert histories[index] == reference[index][:len(histories[index])]
                    if active[index]:
                        assert kv[index][:len(histories[index]) - 1] == histories[index][:-1]
            assert histories == reference
    assert rejected
    print('PASS virtual placeholder overwrite, rejection and divergent-row greedy output; CPU simulation only')


if __name__ == '__main__':
    main()
