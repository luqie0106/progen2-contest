"""Reuse the full K16/Graph benchmark, observing actual per-load callables."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write
from load23_subset.config import enabled
import public_test as contest

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--arm', choices=('A', 'B'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
args = p.parse_args()
holder = {}
routes, kernels = [], {}


def load(checkpoint, tokenizer, device):
    from mlp_native import runtime as native_runtime
    path = Path(os.environ['PROGEN_MLP_NATIVE_SO'])
    pre = json.loads((ROOT / 'fc_out_full/prerequisite.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != pre['runtime_identity']['extension_sha256']:
        raise ValueError('Pinned native identity differs')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native_runtime.load_native = lambda: native
    from fc_out_integration.solution import Solution as Control
    from per_load_premerge.solution import Solution as Candidate
    from fc_out_full.fc_callable import FixedFCOut
    from fc_out_splitk8_token.solution import FixedFCOut8
    from fc_out_splitk4.probe import metadata
    solution = (Control if args.arm == 'A' else Candidate)(checkpoint, tokenizer, device)
    holder['solution'] = solution
    generate = solution.generate

    def observed_generate(prefixes, count):
        holder['generated'] = int(count)
        result = generate(prefixes, count)
        if (len(prefixes), int(count)) in ((1, 256), (4, 64)):
            if solution._fc_out_enabled or solution.route_diagnostics()['route'] != 'multi-k16':
                raise ValueError('Retained Load1/4 K16 route changed')
        return result

    solution.generate = observed_generate
    capture = solution._capture

    def observed_capture():
        batch, capacity = solution._key
        active = enabled(batch, capacity, holder['generated'])
        kind = ('splitk8' if args.arm == 'B' else 'splitk4') if active else 'native'
        saved = tuple(part['fc_out'] for part in solution._joined_parts)
        selected = (solution._split8_fc_out if args.arm == 'B' else solution._fixed_fc_out) if active else solution._original_fc_out
        if solution._fc_out_enabled != active or any(a is not b for a, b in zip(saved, selected)):
            raise ValueError('Wrong actual per-load binding')
        counts = dict(native=0, splitk4=0, splitk8=0)

        def wrap(fn):
            actual = 'splitk8' if isinstance(fn, FixedFCOut8) else 'splitk4' if isinstance(fn, FixedFCOut) else 'native'
            def call(x):
                counts[actual] += 1
                return fn(x)
            return call

        for part, fn in zip(solution._joined_parts, saved):
            part['fc_out'] = wrap(fn)
        try:
            capture()
        finally:
            for part, fn in zip(solution._joined_parts, saved):
                part['fc_out'] = fn
        if counts != {k: 108 if k == kind else 0 for k in counts}:
            raise ValueError('Unexpected actual capture calls')
        routes.append(dict(batch=batch, prefix=capacity-holder['generated'], generated=holder['generated'], kind=kind, calls=counts))
        write(args.out / 'per-load-routes.json', routes)
        if active:
            kernels[str(batch)] = {name: metadata(k, args.out, batch, name)
                                   for name, k in zip(('partial', 'finish'), selected[0].compiled)}
            write(args.out / 'per-load-kernels.json', kernels)

    solution._capture = observed_capture
    return solution


# The shared worker passes submission_dir as its first argument.
contest.load_solution = lambda submission_dir, checkpoint, tokenizer, device: load(checkpoint, tokenizer, device)
target = ROOT / ('fc_out_integration' if args.arm == 'A' else 'per_load_premerge')
sys.argv = ['worker.py', '--out', str(args.out), '--entry', 'candidate', '--mode', args.mode,
            '--submission', str(target), '--capture-callables']
runpy.run_path(str(ROOT / 'load14_multi_token_attention/worker.py'), run_name='__main__')

import torch
solution = holder['solution']
if args.mode == 'tokens':
    from full_step_graph_common import check_progress
    cases = json.loads((args.out.parent / 'cases.json').read_text())['loads']
    rows = []
    for batch, case in ((4, cases[2]), (8, cases[1])):
        first = None
        for slot in range(3):
            if slot != 1:
                prefixes, count = case['prefixes'], case['new_tokens']
            elif batch == 4:
                prefixes, count = cases[3]['prefixes'], 32
            else:
                prefixes, count = [p+x[0] for p, x in zip(case['prefixes'], first)], 255
            length = len(solution.tokenizer.encode(prefixes[0]).ids)
            outputs = contest.validate_outputs(solution.generate(prefixes, count), batch, count)
            diag = solution.diagnostics()
            check_progress(diag, 'C', batch, length, count)
            if not bool(torch.isfinite(solution._last_logits).all()):
                raise ValueError('Nonfinite boundary logits')
            if slot == 0:
                first = outputs
            if slot in (0, 2) and outputs != case['reference_outputs']:
                raise ValueError('Boundary public Token mismatch')
            rows.append(dict(batch=batch, prefix=length, generated=count, outputs=outputs, diagnostics=diag))
            write(args.out / 'boundary.json', rows)
from mlp_native_environment import environment
write(args.out / 'extended-environment-after.json', environment(torch))
