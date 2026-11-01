#!/usr/bin/env python3
"""Frozen A/B/C routing experiment; requires real HIP, no simulated timings."""
import argparse
import copy
import inspect
import json
import random
import sys
import time
import traceback
from pathlib import Path

from mlp_native_common import ROOT, compare, git, sha, sources, tensor_info, write
from mlp_routing_stats import summarize

sys.path.insert(0, str(ROOT))


class SharedPlans:
    """Installation-only cache: identical parameters/solutions, one stream, no concurrency."""
    def __init__(self, native):
        self.native = native
        self.plans = {}
        self.requests = 0

    def LinearPlan(self, weight, bias, routes):
        self.requests += 1
        key = (id(weight), id(bias), tuple(sorted(routes.items())))
        if key not in self.plans:
            try:
                self.plans[key] = self.native.LinearPlan(weight, bias, routes)
            except Exception as exc:
                raise RuntimeError(f'Native plan construction failed: unique_plan={len(self.plans)+1}, '
                                   f'request={self.requests}, weight_shape={tuple(weight.shape)}, '
                                   f'device={weight.device}, routes={routes}: {exc}') from exc
        return self.plans[key]


def clone_holder(torch, model):
    def shallow(module):
        result = copy.copy(module)
        result._modules = dict(module._modules)
        return result
    holder = shallow(model)
    holder.transformer = shallow(model.transformer)
    blocks = []
    for block in model.transformer.h:
        new = shallow(block); new.mlp = shallow(block.mlp); blocks.append(new)
    holder.transformer.h = torch.nn.ModuleList(blocks)
    return holder


def measure(torch, fn, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        result = fn()
    enqueue = (time.perf_counter_ns()-start)/1000/repeats
    torch.cuda.synchronize()
    return dict(wall_us=(time.perf_counter_ns()-start)/1000/repeats,
                host_enqueue_us=enqueue)


def prove(torch, mlp, x, mode, phase):
    """Observe actual original/plan entries, outside all performance timing."""
    from mlp_native_decode_only.core import PHASE, ROUTES
    paths = []; handles = []; restore = []
    class Probe:
        def __init__(self, plan, role):
            self.plan, self.role = plan, role
        def forward(self, value):
            paths.append(dict(role=self.role, path='native', entry='forward'))
            return self.plan.forward(value)
        def run(self, value, index):
            paths.append(dict(role=self.role, path='native', entry='run', solution=index))
            return self.plan.run(value, index)
    for role in ROUTES:
        linear = getattr(mlp, role)
        original = linear if mode == 'A' else linear.original
        def hook(module, args, output, role=role):
            paths.append(dict(role=role, path='aten', entry='original Linear'))
        handles.append(original.register_forward_hook(hook))
        if mode != 'A':
            restore.append((linear, linear.plan)); linear.plan = Probe(linear.plan, role)
    token = PHASE.set(phase)
    try:
        mlp(x); torch.cuda.synchronize()
    finally:
        PHASE.reset(token)
        for handle in handles: handle.remove()
        for linear, plan in restore: linear.plan = plan
    m = x.numel() // x.shape[-1]
    expected = 'native' if mode.startswith('C') and phase == 'decode' and m in (1,4,8) else 'aten'
    if len(paths) != 2 or {p['role'] for p in paths} != set(ROUTES) or any(p['path'] != expected for p in paths):
        raise ValueError('Actual route mismatch: '+str(paths))
    for path in paths:
        if path['path'] == 'native': path['solution'] = ROUTES[path['role']][m]
    return paths


def run(out, cfg, torch, contest):
    from mlp_native_capture import capture
    from mlp_native.runtime import load_native
    from mlp_native_decode_only.core import PHASE, ROUTES
    from mlp_routing_variants import envelope, install
    if cfg['routes'] != {r: {str(m): v for m,v in routes.items()} for r,routes in ROUTES.items()}:
        raise ValueError('Frozen solutions mismatch')
    solution, calls, _ = capture(out, torch, contest)
    native = load_native()
    write(out/'native-runtime.json', dict(library=native.library(),
                                         library_sha256=sha(native.library()), version=native.version()))
    holders = {}; modes = cfg['modes']
    shared = SharedPlans(native)
    for mode in modes:
        holders[mode] = clone_holder(torch, solution.model)
        try:
            if mode != 'A': install(holders[mode], shared, mode)
        finally:
            write(out/'plan-installation.json', dict(mode=mode, requests=shared.requests,
                  unique_plans=len(shared.plans), expected_unique_plans=54,
                  sharing='Identical parameter objects and frozen routes; sequential execution only'))
    if len(shared.plans) != 54 or shared.requests != 54*(len(modes)-1):
        raise ValueError('Unexpected shared plan installation coverage')
    inputs = {k:v for k,v in calls.items() if v['meta']['role'] == 'fc_in'}
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    expected = {f'{c["id"]}:{layer}:fc_in:{phase}' for c in cases
                for layer in cfg['layers'] for phase in ('prefill','decode')}
    if set(inputs) != expected or {v['meta']['M'] for v in inputs.values()} != set(cfg['M']):
        raise ValueError('Incomplete real-input coverage')
    numerical = []; routes = []; summaries = []
    # All variants use identical shared parameters and the same captured tensors.
    with (out/'raw.jsonl').open('x') as raw:
        for key, sample in sorted(inputs.items()):
            meta = sample['meta']; layer = meta['layer']; phase = meta['phase']
            print(f'CASE {key} M={meta["M"]}', flush=True)
            x = sample['input'].to('cuda:0')
            mlps = {m: h.transformer.h[layer].mlp for m,h in holders.items()}
            a = mlps['A']; activated = a.act(a.fc_in(x))
            for mode, mlp in mlps.items():
                if mlp.act is not a.act:
                    raise ValueError('Activation not shared')
                for role in ROUTES:
                    if getattr(mlp,role).weight is not getattr(a,role).weight or getattr(mlp,role).bias is not getattr(a,role).bias:
                        raise ValueError('Parameters not shared')
                routes.append(dict(capture=key, mode=mode, paths=prove(torch,mlp,x,mode,phase)))
            write(out/'routes.json', routes)
            token = PHASE.set(phase)
            try:
                for target in cfg['targets']:
                    value = activated if target == 'fc_out' else x
                    fns = {m: (lambda mlp=mlp: mlp(x)) if target == 'MLP'
                           else (lambda mlp=mlp: getattr(mlp,target)(value)) for m,mlp in mlps.items()}
                    reference = fns['A']()
                    for mode, fn in fns.items():
                        check = compare(torch, reference, fn())
                        numerical.append(dict(capture=key,target=target,mode=mode,**check))
                        write(out/'numerical.json', numerical)
                        if not check['passed']: raise ValueError('NUMERICAL_FAILURE')
                    for scope in cfg['scopes']:
                        measured = fns
                        if scope == 'phase_envelope':
                            # Isolates real wrapper mechanics, NOT complete transformer block latency.
                            def adapter(fn):
                                def forward(hidden_states, layer_past=None): return fn()
                                return forward
                            measured = {}
                            past = (x.new_empty((1,1,1,1)), x.new_empty((1,1,1,1))) if phase == 'decode' else None
                            for mode, fn in fns.items():
                                base = adapter(fn)
                                wrapped = base if mode == 'A' else envelope(base, inspect.signature(base))
                                measured[mode] = lambda wrapped=wrapped: wrapped(x, layer_past=past)
                        for fn in measured.values():
                            for _ in range(cfg['warmup']): fn()
                        torch.cuda.synchronize()
                        rows = []
                        rng = random.Random(cfg['seed'])
                        for block in range(cfg['blocks']):
                            order = list(modes); rng.shuffle(order)
                            for leg, mode in enumerate(order+order[::-1]):
                                row = dict(capture=key,layer=layer,M=meta['M'],phase=phase,
                                           target=target,scope=scope,block=block,leg=leg,mode=mode,
                                           **measure(torch,measured[mode],cfg['repeats']))
                                raw.write(json.dumps(row, allow_nan=False)+'\n'); raw.flush(); rows.append(row)
                        summaries.append(dict(capture=key,target=target,scope=scope,
                                              input=tensor_info(value),
                                              statistics=summarize(rows,modes,cfg['bootstrap'],cfg['seed'])))
                        write(out/'summary.json', summaries)
            finally:
                PHASE.reset(token)
    if len(summaries) != 24*len(cfg['targets'])*len(cfg['scopes']):
        raise ValueError('Incomplete experiment')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(); out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config_path = ROOT/'tools/mlp_routing_config.json'
    cfg = json.loads(config_path.read_text()); (out/'config.json').write_bytes(config_path.read_bytes())
    identity = dict(branch=git('branch','--show-current'),head=git('rev-parse','HEAD'),
                    worktree=git('status','--porcelain'),sources=sources(),config_sha256=sha(config_path))
    write(out/'identity.json', identity)
    status = dict(status='BLOCKED',hardware='NOT_RUN',identity=identity)
    try:
        if identity['branch'] != 'feat/mlp-native-routing-overhead' or identity['worktree']:
            raise ValueError('Requires clean dedicated branch')
        import os
        for name in ('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING'):
            if os.environ.get(name,'0') != '0': raise ValueError(name+' must be 0')
            os.environ[name] = '0'
        import public_test as contest
        contest.configure_runtime()
        import torch
        from mlp_native_environment import environment, require_runtime
        env = environment(torch); write(out/'environment.json',env); require_runtime(torch,env)
        if not str(env.get('arch','')).startswith('gfx936'):
            raise ValueError('This frozen experiment requires BW/gfx936')
        status['hardware'] = 'STARTED'
        with torch.inference_mode(): run(out,cfg,torch,contest)
        status.update(status='COMPLETED',hardware='MEASURED')
    except Exception as exc:
        status.update(error=str(exc),traceback=traceback.format_exc())
        if status['hardware'] == 'STARTED': status['status'] = 'FAILED'
    evidence = {str(p.relative_to(out)):sha(p) for p in out.iterdir() if p.is_file()}
    write(out/'evidence-sha256.json', evidence)
    write(out/'status.json', status)
    print(json.dumps({k:v for k,v in status.items() if k != 'identity'},indent=2))
    return 0 if status['status'] == 'COMPLETED' else 2


if __name__ == '__main__': sys.exit(main())
