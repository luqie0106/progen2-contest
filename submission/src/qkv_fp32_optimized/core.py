"""Change only the QKV split in the full-head cached RoPE forward."""
import ast
import torch
from attention_rope_layout.core import install_full_head
from qkv_grouped.core import group_perm


def grouped_split(tree):
    body = tree.body[0].body
    begin = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == 'mp_num')
    end = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) == 'seq_len')
    expected = ast.parse('''
mp_num = 8
qkv_split = qkv.reshape(qkv.shape[:-1] + (mp_num, -1))
local_dim = self.head_dim * self.num_attention_heads // mp_num
query, value, key = torch.split(qkv_split, local_dim, dim=-1)
query = self._split_heads(query, self.num_attention_heads, self.head_dim, mp_num=mp_num)
key = self._split_heads(key, self.num_attention_heads, self.head_dim, mp_num=mp_num)
value = self._split_heads(value, self.num_attention_heads, self.head_dim, mp_num=mp_num)
value = value.permute(0, 2, 1, 3)
''').body
    if [ast.dump(n) for n in body[begin:end]] != [ast.dump(n) for n in expected]:
        raise ValueError('Upstream QKV split changed; review before installation')
    body[begin:end] = ast.parse('''
query, value, key = torch.split(qkv, self.embed_dim, dim=-1)
head_shape = qkv.shape[:-1] + (self.num_attention_heads, self.head_dim)
query = query.view(head_shape)
key = key.view(head_shape)
value = value.view(head_shape).permute(0, 2, 1, 3)
''').body


def install_grouped_full_head(model, attention_type, max_positions):
    modules = [m for m in model.modules() if isinstance(m, attention_type)]
    for m in modules:
        if getattr(m, '_qkv_grouped', False):
            raise RuntimeError('Grouped QKV already installed')
        if (m.num_attention_heads % 8 or m.embed_dim != m.num_attention_heads * m.head_dim
                or tuple(m.qkv_proj.weight.shape) != (3*m.embed_dim, m.embed_dim)
                or m.qkv_proj.bias is not None):
            raise ValueError('Expected upstream bias-free mp_num=8 QKV projection')
    tables, count = install_full_head(model, attention_type, max_positions,
                                      split_transform=grouped_split)
    for m in modules:
        perm = group_perm(m.num_attention_heads, m.head_dim).to(m.qkv_proj.weight.device)
        with torch.no_grad():
            m.qkv_proj.weight.copy_(m.qkv_proj.weight.index_select(0, perm))
        m._qkv_grouped = True
    return tables, count
