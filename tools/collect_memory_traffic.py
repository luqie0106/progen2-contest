#!/usr/bin/env python3
"""One warm, short generation window under external ROCProfiler v1 counters."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compile_recording import CompileRecorder
from memory_traffic import CaptureGate, GROUPS, configuration
import public_test as contest


def collect(args):
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    config = configuration(args.group)
    os.environ.update(PROGEN_ATTENTION_BACKEND=config['attention_backend'],
                      PROGEN_QKV_LAYOUT=config['qkv_layout'], PROGEN_COMPILE_SCOPE=config['compile_scope'],
                      PROGEN_COMPILE_MODE=config['mode'], PROGEN_COMPILE_DYNAMIC=config['dynamic'])
    data = dict(status='running', purpose='short_window_counter_diagnostic_not_benchmark',
                group=args.group, configuration=config, load_id=args.load, tokens=args.tokens,
                warmup=args.warmup, warmup_calls=[])
    gate = None
    recorder = None
    def save():
        if gate is not None:
            data['capture_switches'] = gate.switches
        output.write_text(json.dumps(data, indent=2) + '\n')
    save()
    try:
        contest.configure_runtime()
        import torch
        from tokenizers import Tokenizer
        from torch_compile.core import environment
        data['environment'] = environment()
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('Requires HIP DCU')
        torch.cuda.init()
        torch.cuda.synchronize()
        gate = CaptureGate()
        gate.switch(False)
        props = torch.cuda.get_device_properties(0)
        data['device'] = str(props)
        if not props.gcnArchName.startswith('gfx936:'):
            raise RuntimeError('Counter layout validated only on gfx936')
        loads = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
        load = next(row for row in loads if row['id'] == args.load)
        batch, length, full_tokens = (int(load[k]) for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
        if not 1 <= args.tokens <= full_tokens:
            raise ValueError('tokens must be positive and no greater than the reference length')
        reference = contest.validate_outputs(load['reference_outputs'], batch, full_tokens)
        reference = [row[:args.tokens] for row in reference]
        tokenizer = Tokenizer.from_file(str(ROOT / 'progen2/tokenizer.json'))
        contest.validate_prefixes(tokenizer, load['prefixes'], batch, length)
        print('Loading model with capture disabled', flush=True)
        solution = contest.load_solution(ROOT / config['submission'],
                                         ROOT / 'progen2/checkpoints/progen2-medium',
                                         ROOT / 'progen2/tokenizer.json', 'cuda:0')
        data['solution_metadata'] = solution.metadata
        recorder = CompileRecorder(solution)
        for index in range(args.warmup):
            print(f'Warmup {index + 1}/{args.warmup} with capture disabled', flush=True)
            solution.reset()
            ticket = recorder.begin(args.load, 'warmup', index + 1)
            result = solution.generate(load['prefixes'], args.tokens)
            torch.cuda.synchronize()
            call = recorder.finish(ticket)
            contest.validate_outputs(result, batch, args.tokens)
            if result != reference:
                raise ValueError('Warmup output differs from short reference')
            data['warmup_calls'].append(call)
            save()
        solution.reset()
        ticket = recorder.begin(args.load, 'counter_window', 0)
        print('BEGIN counter window (prefill plus early decode)', flush=True)
        start = time.perf_counter()
        with gate.capture(torch.cuda.synchronize):
            result = solution.generate(load['prefixes'], args.tokens)
        data['instrumented_wall_s'] = time.perf_counter() - start
        data['call'] = recorder.finish(ticket)
        print('END counter window', flush=True)
        contest.validate_outputs(result, batch, args.tokens)
        same = sum(a == b for row, ref in zip(result, reference) for a, b in zip(row, ref))
        data.update(same=same, total=batch * args.tokens, consistency_rate=same / (batch * args.tokens))
        if same != data['total']:
            raise ValueError('Captured output differs from short reference')
        if recorder.available and data['call']['new_backend_invocations'] != 0:
            raise RuntimeError('New compilation occurred inside the counter window')
        data['status'] = 'completed'
    except BaseException:
        data['status'] = 'failed'
        data['traceback'] = traceback.format_exc()
        raise
    finally:
        try:
            if recorder is not None:
                recorder.finish_pending(error='collector failed')
                data['compile_recording'] = recorder.summary()
        finally:
            save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group', choices=GROUPS, required=True)
    p.add_argument('--load', default='load1_b1_l32_g256')
    p.add_argument('--tokens', type=int, default=8)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.warmup < 1 or args.tokens < 1:
        p.error('warmup and tokens must be positive')
    collect(args)


if __name__ == '__main__':
    main()
