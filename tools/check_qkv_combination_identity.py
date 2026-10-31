#!/usr/bin/env python3
"""Check same-process identity audit with real constructors and CPU-only loader substitutes."""
import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from baseline.solution import Solution as Baseline
from check_rope_cache import upstream_attention
from check_rope_fp32_fused_mlp import ProGenMLP
from attention_rope_layout.solution import Solution as A
from qkv_fp32_optimized.solution import Solution as B
from qkv_combination_worker import identity


def main():
    attention,_=upstream_attention()
    cfg=NS(max_position_embeddings=64,attn_pdrop=0.,resid_pdrop=0.,
           hidden_size=64,num_attention_heads=8,rotary_dim=4)
    def load(s,*args,**kw):
        model=torch.nn.Module()
        model.transformer=torch.nn.Module()
        blocks=[]
        for _ in range(27):
            block=torch.nn.Module()
            block.attn=attention(cfg)
            block.mlp=ProGenMLP()
            blocks.append(block)
        model.transformer.h=torch.nn.ModuleList(blocks)
        s.model=model.eval()
        s.device=torch.device('cpu')
    with patch.object(Baseline,'__init__',load), patch.dict(sys.modules,{
        'models.progen.modeling_progen':NS(ProGenAttention=attention),
        'mlp_fusion.triton_gelu':NS(fused_gelu=lambda x:x)}), \
        patch('torch.cuda.get_device_name',return_value='CPU MOCK; NOT DCU'), redirect_stdout(io.StringIO()):
        a=A('unused','unused','cpu'); b=B('unused','unused','cpu')
        ia=identity(a,'attention_rope_layout'); ib=identity(b,'qkv_fp32_optimized')
        assert ia['metadata']['rope_full_head_output'] and ib['metadata']['grouped_modules']==27
        assert ia['observed_attention'][0]['sdpa_code_sha256']==ib['observed_attention'][0]['sdpa_code_sha256']
        assert ia['observed_attention'][0]['forward_code_sha256']!=ib['observed_attention'][0]['forward_code_sha256']
        # A copied label cannot make a non-grouped runtime pass as grouped.
        try:
            identity(a,'qkv_fp32_optimized')
        except AssertionError:
            pass
        else:
            raise AssertionError('A runtime was accepted under a B identity')
    print('PASS: actual parent constructors, 27-layer installed-object audit and mislabeled configuration rejection; CPU mocks only')


if __name__=='__main__':
    main()
