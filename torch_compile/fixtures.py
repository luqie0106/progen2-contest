"""Execute actual source definitions without transformers or model weights."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def definitions(real_width=False):
    path = ROOT / 'progen2/models/progen/modeling_progen.py'
    tree = ast.parse(path.read_text())
    names = {'fixed_pos_embedding', 'rotate_every_two', 'apply_rotary_pos_emb',
             'ProGenAttention', 'ProGenMLP', 'ProGenBlock'}
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    # Use the installed activation implementation, as the actual model does.
    from transformers.activations import ACT2FN
    ns = dict(torch=torch, nn=nn, ACT2FN=ACT2FN)
    exec(compile(tree, str(path), 'exec'), ns)
    width = 1536 if real_width else 128
    config = SimpleNamespace(max_position_embeddings=1024, attn_pdrop=0., resid_pdrop=0.,
                             hidden_size=width, num_attention_heads=16, rotary_dim=48 if real_width else 8,
                             n_embd=width, n_inner=None, layer_norm_epsilon=1e-5,
                             activation_function='gelu_new')
    return ns, config
