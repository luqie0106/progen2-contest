"""Fixed-work FP32 tree-attention probe; never used by submission.generate."""
from tools.racer_gate0_logic import build_tree


def prepare_tree(root, adjacency, budget=32, breadth=8):
    nodes, missing = build_tree(root, adjacency, budget, breadth)
    depths, ancestors = [], []
    for index, (_, parent, _) in enumerate(nodes):
        chain = [index]
        while parent >= 0:
            chain.append(parent)
            parent = nodes[parent][1]
        depths.append(len(chain) - 1)
        ancestors.append(chain)
    return dict(tokens=[node[0] for node in nodes], parents=[node[1] for node in nodes],
                depths=depths, ancestors=ancestors, missing=missing)


def tensors_for_trees(trees, prefix_length, capacity, torch, device):
    """Each node has its own KV slot; only its ancestors and itself are visible."""
    budget = 32
    batch = len(trees)
    tokens = torch.empty((batch, budget), dtype=torch.long, device=device)
    positions = torch.empty((batch, budget), dtype=torch.long, device=device)
    mask = torch.zeros((batch, budget, capacity + budget), dtype=torch.bool, device=device)
    mask[:, :, :prefix_length] = True
    for row, tree in enumerate(trees):
        count = len(tree['tokens'])
        if count > budget:
            raise ValueError('Tree exceeds frozen node budget')
        tokens[row].fill_(tree['tokens'][0])
        positions[row].fill_(prefix_length)
        tokens[row, :count] = torch.tensor(tree['tokens'], dtype=torch.long, device=device)
        positions[row, :count] = torch.tensor([prefix_length + d for d in tree['depths']],
                                              dtype=torch.long, device=device)
        for index, chain in enumerate(tree['ancestors']):
            mask[row, index, [capacity + ancestor for ancestor in chain]] = True
        for index in range(count, budget):
            mask[row, index, capacity + index] = True
    return tokens, positions, mask


def verify(solution, tokens, positions, mask, keys, values, capacity):
    import torch
    from torch.nn import functional as F
    from cross_module_gemm.core import project

    batch, width = tokens.shape
    rotary_width = solution.sin.shape[1]
    sin = solution.sin[positions].unsqueeze(2)
    cos = solution.cos[positions].unsqueeze(2)

    def rotate(tensor):
        rotary = tensor[..., :rotary_width]
        paired = torch.stack((-rotary[..., 1::2], rotary[..., ::2]), dim=-1).flatten(-2)
        return torch.cat((rotary * cos + paired * sin, tensor[..., rotary_width:]), dim=-1)

    h = solution.model.transformer.drop(solution.model.transformer.wte(tokens))
    for layer, block in enumerate(solution.blocks):
        x = block.ln_1(h)
        qkv, mlp_input = project(x, solution._joined_weights[layer],
                                 solution._joined_biases[layer], solution.width)
        q, v, k = qkv.split(solution.width, dim=-1)
        shape = (batch, width, solution.heads, solution.head_width)
        q = rotate(q.view(shape)).transpose(1, 2)
        k = rotate(k.view(shape)).transpose(1, 2)
        keys[layer][:, :, capacity:capacity + width].copy_(k)
        values[layer][:, :, capacity:capacity + width].copy_(v.view(shape).transpose(1, 2))
        out = F.scaled_dot_product_attention(q, keys[layer], values[layer],
            attn_mask=mask[:, None], dropout_p=0.0, is_causal=False, scale=solution.scales[layer])
        out = out.transpose(1, 2).contiguous().view(batch, width, solution.width)
        out = block.attn.resid_dropout(block.attn.out_proj(out))
        mlp = block.mlp
        h = out + mlp.dropout(mlp.fc_out(mlp.act(mlp_input))) + h
    logits = solution.model.lm_head(solution.model.transformer.ln_f(h))
    return solution.allowed_ids[logits.index_select(-1, solution.allowed_ids).argmax(dim=-1)]
