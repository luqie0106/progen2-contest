#!/usr/bin/env python3
"""Record actual installed objects in the same process that runs the workload."""
import argparse
import hashlib
import json
import marshal
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def identity(solution, entry):
    import torch
    from attention_rope_layout.core import FullHeadTables
    from mlp_fusion.gelu import FusedNewGELU
    from attention_core.core import install_sdpa
    expected = entry == 'qkv_fp32_optimized'
    modules = []
    for path, m in solution.model.named_modules():
        if type(m).__name__ != 'ProGenAttention':
            continue
        forward = m.forward.__func__
        assert forward.__kwdefaults__['_forward'].__self__ is m
        inner = forward.__kwdefaults__['_forward'].__func__
        core = m._attn.__func__
        assert core.__code__ in install_sdpa.__code__.co_consts
        assert inner.__globals__['fixed_pos_embedding'].__self__ is solution.rope_tables
        assert inner.__globals__['apply_full_head'].__self__ is solution.rope_tables
        assert ('view' in inner.__code__.co_names) == expected
        assert ('_split_heads' in inner.__code__.co_names) != expected
        assert bool(getattr(m, '_qkv_grouped', False)) == expected
        closure = dict(zip(core.__code__.co_freevars, (c.cell_contents for c in core.__closure__)))
        assert closure['layout'] == 'native'
        assert core.__kwdefaults__['_scale'] == 1.0 / float(m.scale_attn)
        modules.append(dict(path=path, grouped=expected, weight_shape=list(m.qkv_proj.weight.shape),
                            weight_stride=list(m.qkv_proj.weight.stride()),
                            forward_code_sha256=hashlib.sha256(marshal.dumps(inner.__code__)).hexdigest(),
                            sdpa_code_sha256=hashlib.sha256(marshal.dumps(core.__code__)).hexdigest(),
                            forward_names=list(inner.__code__.co_names)))
    mlps = [m for m in solution.model.modules() if type(m).__name__ == 'ProGenMLP']
    assert len(modules) == len(mlps) == 27
    assert all(isinstance(m.act, FusedNewGELU) for m in mlps)
    assert isinstance(solution.rope_tables, FullHeadTables)
    assert {p.dtype for p in solution.model.parameters()} == {torch.float32}
    metadata = solution.metadata
    for key in ('rope_cache','rope_expanded','rope_fp32_fused','rope_full_head_output','mlp_fusion_installed'):
        assert metadata[key], key
    assert metadata['attention_backend'] == 'sdpa-math'
    assert not metadata['compile_enabled'] and not metadata['kv_cache_optimization']
    return dict(entry=entry, pid=os.getpid(), metadata=metadata,
                observed_attention=modules, observed_gelu_count=len(mlps),
                table_class=type(solution.rope_tables).__module__+'.'+type(solution.rope_tables).__name__,
                torch=torch.__version__, hip=torch.version.hip,
                device=torch.cuda.get_device_name(solution.device),
                torch_config=torch.__config__.show(),
                env={k:v for k,v in os.environ.items() if k.startswith(('PROGEN_','HIP_','ROCR_','CUDA_','OMP_','MKL_','HSA_','PYTORCH_'))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('smoke','bench'), required=True)
    parser.add_argument('--entry', choices=('attention_rope_layout','qkv_fp32_optimized'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original = contest.load_solution
    def load(*a, **kw):
        solution = original(*a, **kw)
        observed = identity(solution, args.entry)
        (args.out/'runtime.json').write_text(json.dumps(observed,indent=2)+'\n')
        print('OBSERVED_RUNTIME='+json.dumps(observed,sort_keys=True),flush=True)
        return solution
    contest.load_solution = load
    if args.mode == 'bench':
        sys.argv = ['benchmark_inference.py','--submission',args.entry,'--device','cuda:0',
                    '--warmup','3','--repeat','5','--measurement-timestamps',
                    '--output-root',str(args.out/'raw')]
        runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
    else:
        import torch
        from diagnose_precision import capture
        contest.configure_runtime()
        assert torch.version.hip and torch.cuda.is_available(), 'Real HIP required'
        solution = load(ROOT/args.entry,ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
        case = next(x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if x['batch_size']==8)
        native = solution.generate(case['prefixes'],8)
        free = capture(solution,case['prefixes'],8)
        assert free['outputs'] == native
        shared = None
        if args.entry == 'qkv_fp32_optimized':
            ref = torch.load(args.out.parent/'smoke-A/capture.pt',weights_only=False)
            shared = capture(solution,case['prefixes'],8,ref['free']['tokens'])
        torch.save(dict(free=free,shared=shared),args.out/'capture.pt')
        public_same = sum(a==b for x,y in zip(native,case['reference_outputs']) for a,b in zip(x,y[:8]))
        (args.out/'result.json').write_text(json.dumps(dict(status='completed',same=public_same,total=64)))
        assert public_same == 64


if __name__ == '__main__':
    main()
