"""Observe fc_out around the existing K16/full-Graph worker and timers."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from mlp_native_common import write
from load23_subset.config import enabled
import public_test as contest

p = argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--arm',choices=('A','B'),required=True)
p.add_argument('--mode',choices=('tokens','bench'),required=True)
args = p.parse_args()
original_load = contest.load_solution
holder = {}; routes = []; kernels = {}


def load(*a,**kw):
    from mlp_native import runtime as native_runtime
    path = Path(os.environ['PROGEN_MLP_NATIVE_SO'])
    prerequisite = json.loads((ROOT/'fc_out_full/prerequisite.json').read_text())
    expected = prerequisite['runtime_identity']['extension_sha256']
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Pinned extension differs from the accepted SHA-256')
    # The shared worker has configured and imported Torch before calling load.
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native_runtime.load_native = lambda: native
    solution = original_load(*a,**kw)
    from fc_out_full.fc_callable import FixedFCOut
    from fc_out_splitk4.probe import metadata
    holder['solution'] = solution
    generate = solution.generate
    def observed_generate(prefixes, count):
        holder['generated'] = int(count)
        outputs = generate(prefixes, count)
        if (len(prefixes),int(count)) in ((1,256),(4,64)) and getattr(solution,'_fc_out_enabled',False):
            raise ValueError('fc_out enabled on retained K16 request')
        return outputs
    solution.generate = observed_generate
    capture = solution._capture
    def observed_capture():
        batch, capacity = solution._key
        active = args.arm == 'B' and enabled(batch, capacity, holder['generated'])
        saved = tuple(p['fc_out'] for p in solution._joined_parts)
        if getattr(solution,'_fc_out_enabled',False) != active:
            raise ValueError('Wrong actual fc_out route')
        for layer,fn in enumerate(saved):
            if active:
                if fn is not solution._fixed_fc_out[layer]:raise ValueError('Wrong fixed callable binding')
            elif isinstance(fn,FixedFCOut) or type(getattr(fn,'__self__',None)).__name__ != 'LinearPlan':
                raise ValueError('Native callable lost')
        counts = dict(native=0, splitk4=0)
        def wrap(fn):
            kind = 'splitk4' if isinstance(fn,FixedFCOut) else 'native'
            def call(x):counts[kind] += 1; return fn(x)
            return call
        for parts,fn in zip(solution._joined_parts,saved):parts['fc_out'] = wrap(fn)
        try:capture()
        finally:
            for parts,fn in zip(solution._joined_parts,saved):parts['fc_out'] = fn
        expected = dict(native=0 if active else 108,splitk4=108 if active else 0)
        if counts != expected:raise ValueError('Wrong actual fc_out capture count')
        routes.append(dict(batch=batch,prefix=capacity-holder['generated'],generated=holder['generated'],
                           enabled=active,fc_calls=counts))
        write(args.out/'fc-routes.json',routes)
        if active:
            kernels[str(batch)] = {name:metadata(k,args.out,batch,name)
                                  for name,k in zip(('partial','finish'),solution._fixed_fc_out[0].compiled)}
            write(args.out/'candidate-kernels.json',kernels)
    solution._capture = observed_capture
    return solution


contest.load_solution = load
target = ROOT/('load14_load23_scoped' if args.arm=='A' else 'submission')
# Both arms have the accepted K16 dispatcher, so use the router diagnostic checks.
sys.argv = ['worker.py','--out',str(args.out),'--entry','candidate','--mode',args.mode,
            '--submission',str(target),'--capture-callables']
runpy.run_path(str(ROOT/'load14_multi_token_attention/worker.py'),run_name='__main__')

import torch
solution = holder['solution']
if args.mode == 'tokens':
    from full_step_graph_common import check_progress
    cases = json.loads((args.out.parent/'cases.json').read_text())['loads']
    reference = None if args.arm=='A' else json.loads((args.out.parent/'tokens-A/boundary.json').read_text())
    rows = []
    for batch,case in ((4,cases[2]),(8,cases[1])):
        first = None
        for slot in range(3):
            if slot != 1:prefixes,count = case['prefixes'],case['new_tokens']
            elif batch == 4:prefixes,count = cases[3]['prefixes'],32
            else:prefixes,count = [p+x[0] for p,x in zip(case['prefixes'],first)],255
            length = len(solution.tokenizer.encode(prefixes[0]).ids)
            if length+count != (544 if batch==4 else 288):raise ValueError('Wrong boundary capacity')
            outputs = contest.validate_outputs(solution.generate(prefixes,count),batch,count)
            if not bool(torch.isfinite(solution._last_logits).all()):raise ValueError('Nonfinite boundary logits')
            diag = solution.diagnostics(); check_progress(diag,'C',batch,length,count)
            if slot == 0:first = outputs
            if slot in (0,2) and outputs != case['reference_outputs']:raise ValueError('Boundary public Token mismatch')
            if reference is not None and outputs != reference[len(rows)]['outputs']:raise ValueError('Boundary differs from A')
            rows.append(dict(batch=batch,prefix=length,generated=count,outputs=outputs,diagnostics=diag))
            write(args.out/'boundary.json',rows)
else:
    memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
    batch,capacity = solution._key
    for _ in range(100):solution._allocate(batch,capacity)
    samples = []
    for _ in range(21):
        start = time.perf_counter_ns()
        for _ in range(1000):solution._allocate(batch,capacity)
        samples.append((time.perf_counter_ns()-start)/1000)
    write(args.out/'engineering.json',dict(memory=memory,steady_allocate=dict(samples_ns=samples,
          median_ns=statistics.median(samples),shape=[batch,capacity],scope='after all timers, inactive fc_out; includes observers')))
from mlp_native_environment import environment
write(args.out/'extended-environment-after.json',environment(torch))
