#!/usr/bin/env python3
"""Real-input block/MLP diagnostics only; no full baseline Benchmark or profiler."""
import argparse
import inspect
import json
from pathlib import Path
import random
import sys
import traceback

from mlp_native_common import ROOT, compare, git, sha, sources, tensor_info, write
from mlp_routing_overhead import clone_holder, measure, SharedPlans
from mlp_routing_stats import summarize

sys.path.insert(0, str(ROOT))
MODES = ['A', 'B', 'C']
CONFIG = dict(control='qk_joint_rope', layers=[0, 13, 26], warmup=8,
              blocks=12, repeats=16, bootstrap=3000, seed=20261101,
              scopes=['block', 'mlp_bound'], full_tokens='NOT_RUN', benchmark='NOT_RUN')

# Known server exceptions plus root-level data archives. The experiment never
# loads these archives; tracked edits and unknown source/scripts remain blocking.
SERVER_UNTRACKED = frozenset({
    'checkpoints', 'fixed-attention-results.tar.gz', 'fixed-mlp-results.tar.gz',
    'low-precision-evidence.tar.gz', 'precision-boundary-results.tar.gz',
    'precision-point-results.tar.gz', 'precision-review-results.tar.gz',
    'reports/._fp32_integration_current_state.md', 'tools/probe_hip_graph.py',
    'tunableop_results0.csv',
    'capture.IUOXOjWi.tar.gz',
    'native-api-20261101T094546Z.tar.gz',
})


def validate_checkout(identity):
    if identity['branch'] != 'feat/mlp-block-dispatch':
        raise ValueError('Expected feat/mlp-block-dispatch; actual branch='+repr(identity['branch']))
    blocked = [line for line in identity['worktree'].splitlines()
               if not (line.startswith('?? ') and
                       (line[3:] in SERVER_UNTRACKED or
                        ('/' not in line[3:] and line[3:].endswith('.tar.gz'))))]
    if blocked:
        raise ValueError('Unapproved checkout changes (preserved):\n'+'\n'.join(blocked))


def checkout_identity():
    return dict(branch=git('branch','--show-current'), head=git('rev-parse','HEAD'),
                worktree=git('status','--porcelain'), sources=sources())


def map_tensors(torch, value, device):
    if isinstance(value, torch.Tensor):
        result = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=device)
        result.copy_(value.detach())
        return result
    if isinstance(value, tuple): return tuple(map_tensors(torch, x, device) for x in value)
    if isinstance(value, list): return [map_tensors(torch, x, device) for x in value]
    if isinstance(value, dict): return {k: map_tensors(torch, v, device) for k, v in value.items()}
    return value


def check_tree(torch, a, b):
    if isinstance(a, torch.Tensor):
        result = compare(torch, a, b)
        if not result['passed']: raise ValueError('NUMERICAL_FAILURE: '+str(result))
        return result
    if isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b): raise ValueError('Output structure changed')
        return [check_tree(torch, x, y) for x, y in zip(a, b)]
    if a != b: raise ValueError('Output metadata changed')
    return a


def capture(out, torch, contest):
    from mlp_native_decode_only.core import phase_from_past
    solution = contest.load_solution(ROOT/'qk_joint_rope', ROOT/'progen2/checkpoints/progen2-medium',
                                     ROOT/'progen2/tokenizer.json', 'cuda:0')
    if not solution.metadata['qk_joint_rope']: raise ValueError('Joint-QK control disabled')
    source = Path(inspect.getsourcefile(type(solution.model.transformer)))
    if sha(source) != sha(ROOT/'progen2/models/progen/modeling_progen.py'):
        raise ValueError('Loaded model source differs from reviewed upstream')
    write(out/'model-runtime.json', dict(metadata=solution.metadata,
          config=solution.model.config.to_dict(), model_source_sha256=sha(source),
          assets={str(p): sha(p) for p in sorted(solution.model_dir.glob('*'))
                  if p.is_file() and p.suffix in ('.json', '.bin', '.safetensors')},
          tokenizer_sha256=sha(solution.tokenizer_path)))
    saved = {}; records = []; handles = []; context = {}
    for layer, block in enumerate(solution.model.transformer.h):
        def hook(module, args, kwargs, layer=layer):
            bound = inspect.signature(type(module).forward).bind(module, *args, **kwargs)
            bound.apply_defaults()
            phase = phase_from_past(bound.arguments['layer_past'])
            x = bound.arguments['hidden_states']
            key = f'{context["load"]}:{layer}:{phase}'
            records.append(dict(key=key, layer=layer, phase=phase, input=tensor_info(x)))
            if layer in CONFIG['layers']:
                saved[key] = dict(layer=layer, phase=phase, M=x.numel()//x.shape[-1],
                                  args=map_tensors(torch, args, 'cpu'),
                                  kwargs=map_tensors(torch, kwargs, 'cpu'))
        handles.append(block.register_forward_pre_hook(hook, with_kwargs=True))
    outputs = []
    try:
        cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        for case in cases:
            context['load'] = case['id']; solution.reset()
            result = solution.generate(case['prefixes'], 2)
            reference = [s[:2] for s in case['reference_outputs']]
            outputs.append(dict(load=case['id'], outputs=result, reference=reference, equal=result==reference))
            write(out/'capture-outputs.json', outputs)
            if result != reference: raise ValueError('Control short capture Token mismatch')
    finally:
        for handle in handles: handle.remove()
    if len(records) != 216 or len(saved) != 24:
        raise ValueError('Incomplete two-step capture')
    write(out/'capture.json', records)
    torch.save(saved, out/'block-inputs.pt')
    return solution, saved


def prove(block, args, kwargs, mode):
    """Observe actual Linear/decode entrances outside timing; no hot-path counters."""
    paths = []; handles = []; original = getattr(block, '_mlp_decode', None)
    for role in ('fc_in', 'fc_out'):
        handles.append(getattr(block.mlp, role).register_forward_pre_hook(
            lambda module, args, role=role: paths.append(role)))
    if original is not None:
        def observed(x):
            paths.append('prebound_'+mode)
            return original(x)
        block._mlp_decode = observed
    try: block(*args, **kwargs)
    finally:
        for handle in handles: handle.remove()
        if original is not None: block._mlp_decode = original
    return paths


def run(out, torch, contest):
    from mlp_native.runtime import load_native
    from mlp_block_dispatch.core import install
    solution, saved = capture(out, torch, contest)
    native = load_native(); shared = SharedPlans(native)
    write(out/'native-runtime.json', dict(library=native.library(),
          library_sha256=sha(native.library()), version=native.version()))
    holders = {mode: clone_holder(torch, solution.model) for mode in MODES}
    install(holders['B'], shared, 'B'); install(holders['C'], shared, 'C')
    if len(shared.plans) != 54: raise ValueError('Expected 54 native plans')
    numerical = []; routes = []; summaries = []; jobs = []
    # Complete all local numerical and route checks before any timing.
    for key, sample in sorted(saved.items()):
        args = map_tensors(torch, sample['args'], 'cuda:0')
        kwargs = map_tensors(torch, sample['kwargs'], 'cuda:0')
        blocks = {m: h.transformer.h[sample['layer']] for m, h in holders.items()}
        x = args[0] if args else kwargs['hidden_states']
        normalized = blocks['A'].ln_1(x)
        use_native = sample['phase']=='decode' and sample['M'] in (1, 4, 8)
        for mode, block in blocks.items():
            paths = prove(block, args, kwargs, mode)
            expected = (['prebound_C'] if mode=='C' else ['prebound_B','fc_in','fc_out']) if use_native and mode!='A' else ['fc_in','fc_out']
            if paths != expected: raise ValueError('Dispatch entrance mismatch: '+str(paths))
            routes.append(dict(case=key, mode=mode, paths=paths))
        write(out/'routes.json', routes)
        fns = {'block': {m: lambda b=b, a=args, k=kwargs: b(*a, **k) for m,b in blocks.items()},
               'mlp_bound': {m: lambda fn=(b._mlp_decode if use_native and m!='A' else b.mlp), x=normalized: fn(x)
                             for m,b in blocks.items()}}
        for scope, modes in fns.items():
            reference = modes['A']()
            for mode, fn in modes.items():
                numerical.append(dict(case=key, scope=scope, mode=mode,
                                      checks=check_tree(torch, reference, fn())))
            jobs.append((key, sample, scope, modes))
        write(out/'numerical.json', numerical)
    with (out/'raw.jsonl').open('x') as raw:
        for key, sample, scope, fns in jobs:
            print(key, scope, flush=True)
            for fn in fns.values():
                for _ in range(CONFIG['warmup']): fn()
            rows = []; rng = random.Random(CONFIG['seed'])
            for block in range(CONFIG['blocks']):
                order = list(MODES); rng.shuffle(order)
                for leg, mode in enumerate(order+order[::-1]):
                    row = dict(case=key, phase=sample['phase'], M=sample['M'],
                               scope=scope, block=block, leg=leg, mode=mode,
                               **measure(torch, fns[mode], CONFIG['repeats']))
                    raw.write(json.dumps(row)+'\n'); raw.flush(); rows.append(row)
            summaries.append(dict(case=key, phase=sample['phase'], M=sample['M'], scope=scope,
                                  statistics=summarize(rows, MODES, CONFIG['bootstrap'], CONFIG['seed'])))
            write(out/'summary.json', summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    write(out/'config.json', CONFIG)
    identity = checkout_identity()
    write(out/'identity.json', identity)
    status = dict(status='BLOCKED', hardware='NOT_RUN', full_tokens='NOT_RUN', benchmark='NOT_RUN')
    try:
        validate_checkout(identity)
        import public_test as contest
        contest.configure_runtime()
        import torch
        from mlp_native_environment import environment, require_runtime
        env = environment(torch); write(out/'environment.json', env); require_runtime(torch, env)
        if not str(env.get('arch','')).startswith('gfx936'): raise ValueError('Requires gfx936')
        status['hardware'] = 'STARTED'
        with torch.inference_mode(): run(out, torch, contest)
        after = checkout_identity()
        write(out/'identity-after.json', after)
        validate_checkout(after)
        if after != identity:
            raise ValueError('Branch/HEAD/worktree/source hashes changed during execution')
        status.update(status='COMPLETED', hardware='MEASURED')
    except Exception as exc:
        status.update(error=str(exc), traceback=traceback.format_exc())
        if status['hardware']=='STARTED': status['status']='FAILED'
    write(out/'evidence-sha256.json', {p.name: sha(p) for p in out.iterdir() if p.is_file()})
    write(out/'status.json', status)
    print(json.dumps(status, indent=2))
    return 0 if status['status']=='COMPLETED' else 2


if __name__ == '__main__': sys.exit(main())
