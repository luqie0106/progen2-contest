#!/usr/bin/env python3
"""Collect FP32 trajectories and replay request-local draft candidates.

Diagnostic only: no tree attention or speed measurement. Requires real HIP.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.racer_gate0_logic import replay

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
MODES = [('single', 1, 1), ('lookup', 16, 1), ('last', 9, 8)] + [
    ('copy', n, k) for n in (8, 16, 32) for k in (2, 4, 8)]


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rankings(scores, allowed):
    # Stable contest tie break: earlier index wins, independently of token ID.
    if any(len(row) != len(allowed) or not all(math.isfinite(x) for x in row) for row in scores):
        raise ValueError('Expected finite logits for every allowed token')
    return [[allowed[i] for i in sorted(range(len(allowed)), key=lambda i: (-row[i], i))]
            for row in scores]


def capture(solution, prefixes, count, torch, journal):
    encoded = [solution.tokenizer.encode(p).ids for p in prefixes]
    if len({len(x) for x in encoded}) != 1:
        raise ValueError('Unequal prefix lengths')
    allowed = solution.allowed_ids.cpu().tolist()
    ids = torch.tensor(encoded, dtype=torch.long, device=solution.device)
    with torch.inference_mode(), solution._math():
        out = solution.model(input_ids=ids, use_cache=True, return_dict=True)
        batch, length = ids.shape
        prefill = out.logits.index_select(-1, solution.allowed_ids).cpu().tolist()
        prompt_rankings = [rankings(row, allowed) for row in prefill]
        journal.write(json.dumps(dict(phase='prefill', prompt=encoded, rankings=prompt_rankings)) + '\n')
        journal.flush()
        next_ids = [rank[-1][0] for rank in prompt_rankings]
        generated = [[] for _ in range(batch)]
        generated_rankings = [[] for _ in range(batch)]
        cache = out.past_key_values
        del out
        for _ in range(count):
            for row, token in zip(generated, next_ids):
                row.append(token)
            inp = torch.tensor(next_ids, dtype=torch.long, device=solution.device).unsqueeze(1)
            out = solution.model(input_ids=inp, past_key_values=cache, use_cache=True, return_dict=True)
            cache = out.past_key_values
            scores = out.logits[:, -1].index_select(-1, solution.allowed_ids).cpu().tolist()
            ranked = rankings(scores, allowed)
            journal.write(json.dumps(dict(phase='decode', tokens=next_ids, rankings=ranked)) + '\n')
            journal.flush()
            for row, rank in zip(generated_rankings, ranked):
                row.append(rank)
            next_ids = [rank[0] for rank in ranked]
            del out
    return [dict(prompt=p, prompt_rankings=pr, generated=g, generated_rankings=gr)
            for p, pr, g, gr in zip(encoded, prompt_rankings, generated, generated_rankings)]


def summarize(rows):
    rounds = [item for row in rows for item in row]
    accepted = sorted(item['accepted'] for item in rounds)
    return dict(row_rounds=[len(row) for row in rows], batch_rounds=max(map(len, rows)),
                total_rounds=len(rounds), accepted_mean=statistics.mean(accepted),
                accepted_p10=accepted[(len(accepted) - 1) // 10],
                advanced_mean=statistics.mean(item['advanced'] for item in rounds),
                nodes_mean=statistics.mean(item['nodes'] for item in rounds),
                no_candidate_rounds=sum(item['nodes'] == 1 for item in rounds),
                missing_expansions=sum(item['missing'] for item in rounds),
                build_seconds=sum(item['build_s'] for item in rounds))


def screen(trace):
    result = []
    for mode, budget, breadth in MODES:
        rows = [replay(row['prompt'], row['prompt_rankings'], row['generated'],
                       row['generated_rankings'], mode, budget, breadth) for row in trace]
        result.append(dict(mode=mode, budget=budget, breadth=breadth,
                           summary=summarize(rows), rows=rows))
    return result


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def execution_identity():
    sources = {}
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix != '.py' or not path.is_file():
            continue
        try:
            relative = path.relative_to(ROOT)
        except ValueError:
            continue
        sources[str(relative)] = sha(path)
    maps = Path('/proc/self/maps').read_text().splitlines()
    paths = sorted({line.split()[-1] for line in maps if line.split()[-1].startswith('/')
                    and any(s in line for s in ('librocblas', 'libhipblas', 'libamdhip64',
                                                'libtorch_hip', '/extensions/'))})
    return dict(loaded_project_sources=sources,
                loaded_libraries=[dict(path=p, sha256=sha(p)) for p in paths if Path(p).is_file()])


def run(output):
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTORCH_TUNABLEOP_ENABLED'] = '0'
    os.environ['PYTORCH_TUNABLEOP_TUNING'] = '0'
    for key, folder in dict(XDG_CACHE_HOME='xdg', XDG_CONFIG_HOME='config', TORCH_HOME='torch',
                            TORCH_EXTENSIONS_DIR='extensions', TORCHINDUCTOR_CACHE_DIR='inductor',
                            TRITON_CACHE_DIR='triton', MIOPEN_USER_DB_PATH='miopen',
                            MIOPEN_CUSTOM_CACHE_DIR='miopen', TMPDIR='tmp').items():
        path = output / 'cache' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    (output / 'cache/config/miopen/miopen-lockfiles').mkdir(parents=True, exist_ok=True)
    sys.pycache_prefix = str(output / 'cache/python')
    result = dict(status='running', decision='INCONCLUSIVE', loads=[],
                  scope='Causal trajectory replay; no tree verification or speed claim')
    write(output / 'result.json', result)
    try:
        import torch
        from submission.solution import Solution
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('Real HIP/DCU is required')
        props = torch.cuda.get_device_properties(0)
        if not getattr(props, 'gcnArchName', '').startswith('gfx936'):
            raise RuntimeError('Expected gfx936')
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.cuda, 'tunable'):
            torch.cuda.tunable.enable(False)
            torch.cuda.tunable.tuning_enable(False)
        subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', BASE, 'HEAD'], check=True)
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        files = ['submission/solution.py', 'fc_out_integration/solution.py',
                 'tools/racer_gate0.py', 'tools/racer_gate0_logic.py', 'multi_token_verification/lookup.py']
        result['identity'] = dict(commit=commit, integration_base=BASE, torch=torch.__version__,
            hip=torch.version.hip, device=str(props), arch=props.gcnArchName,
            sources={name: sha(ROOT / name) for name in files})
        solution = Solution(str(ROOT / 'progen2/checkpoints/progen2-medium'),
                            str(ROOT / 'progen2/tokenizer.json'), 'cuda:0')
        result['precision'] = dict(parameters_fp32=all(p.dtype == torch.float32 for p in solution.model.parameters()),
                                   matmul=torch.get_float32_matmul_precision(),
                                   tf32=torch.backends.cuda.matmul.allow_tf32)
        if not result['precision']['parameters_fp32']:
            raise RuntimeError('Model parameters are not FP32')
        cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']
        for load in cases:
            name = load['id']
            print('CAPTURE', name, flush=True)
            with (output / (name + '.capture.jsonl')).open('w', encoding='utf-8') as journal:
                trace = capture(solution, load['prefixes'], int(load['new_tokens']), torch, journal)
            write(output / (name + '.trace.json'), trace)
            captured = [''.join(solution.tokenizer.id_to_token(t) for t in row['generated']) for row in trace]
            solution.reset()
            control = solution.generate(load['prefixes'], int(load['new_tokens']))
            torch.cuda.synchronize()
            exact = captured == control
            item = dict(load=name, batch=len(trace), generated=int(load['new_tokens']),
                        capture_outputs=captured, control_outputs=control, exact=exact)
            result['loads'].append(item)
            write(output / 'result.json', result)
            if not exact:
                raise RuntimeError('Capture differs from integration: ' + name)
            item['screen'] = screen(trace)
            write(output / 'result.json', result)
            print('COMPLETE', name, flush=True)
        result['identity'].update(execution_identity())
        result['status'] = 'completed'
    except BaseException:
        result['status'] = 'failed'
        result['error'] = traceback.format_exc()
        if 'identity' in result and Path('/proc/self/maps').exists():
            try:
                result['identity'].update(execution_identity())
            except Exception:
                result['identity_error'] = traceback.format_exc()
        write(output / 'result.json', result)
        raise
    write(output / 'result.json', result)


def check(output):
    result = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    if result['status'] != 'completed' or len(result['loads']) != 4:
        raise ValueError('Incomplete screen; inspect result and log')
    assert result['precision'] == dict(parameters_fp32=True, matmul='highest', tf32=False)
    for load in result['loads']:
        assert load['exact'] and load['capture_outputs'] == load['control_outputs']
        trace = json.loads((output / (load['load'] + '.trace.json')).read_text(encoding='utf-8'))
        assert len(trace) == load['batch'] and len(load['screen']) == len(MODES)
        for row in trace:
            assert len(row['generated']) == load['generated']
            assert len(row['prompt']) == len(row['prompt_rankings'])
            assert len(row['generated']) == len(row['generated_rankings'])
            allowed = set(row['prompt_rankings'][0])
            assert len(allowed) == 20
            assert all(len(rank) == 20 and set(rank) == allowed
                       for rank in row['prompt_rankings'] + row['generated_rankings'])
        for test, expected in zip(load['screen'], MODES):
            assert (test['mode'], test['budget'], test['breadth']) == expected
            assert len(test['rows']) == len(trace)
            for recorded, source in zip(test['rows'], trace):
                assert sum(item['advanced'] for item in recorded) == load['generated']
                assert all(item['advanced'] == item['accepted'] + 1 for item in recorded)
                reconstructed = replay(source['prompt'], source['prompt_rankings'], source['generated'],
                                       source['generated_rankings'], *expected)
                without_times = lambda rows: [{k: v for k, v in item.items() if k != 'build_s'} for item in rows]
                assert without_times(recorded) == without_times(reconstructed)
    print('OFFLINE_CHECK=PASS; decision=INCONCLUSIVE; no performance or tree verification claim')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--check', type=Path)
    args = parser.parse_args()
    check(args.check) if args.check else run(args.output)
