#!/usr/bin/env python3
"""Collect full-model logits for a fixed, training-free trend hypothesis.

Diagnostic only: collecting logits adds device work. This is not a timed
candidate, a full speculative generator, or a Benchmark result.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
SOURCES = ('submission/solution.py', 'fc_out_integration/solution.py',
           'fc_out_full/fc_callable.py', 'fc_out_splitk4/kernel.py',
           'load23_subset/config.py', 'load14_load23_scoped/solution.py',
           'load23_scoped/solution.py', 'load23_joined/solution.py',
           'load23_attention/solution.py', 'cap288_effective_length/solution.py',
           'long_kv_attention/solution.py', 'full_step_graph/solution.py',
           'graph_dataflow_fusion/solution.py', 'mlp_native/native.cpp',
           'tools/probe_logit_trend.py')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class CaptureGraph:
    def __init__(self, original, solution, buffer):
        self.original, self.solution, self.buffer = original, solution, buffer
        self.calls = 0

    def replay(self):
        self.original.replay()
        logits = self.solution._decode_logits.index_select(-1, self.solution.allowed_ids)
        self.buffer[:, self.calls, :].copy_(logits)
        self.calls += 1


def analyze(logits, token_ids, allowed):
    import numpy as np
    values = np.asarray(logits, dtype=np.float32)
    ids = np.asarray(token_ids, dtype=np.int64)
    allowed = np.asarray(allowed, dtype=np.int64)
    if values.ndim != 3 or values.shape[2] != len(allowed) or ids.shape != (values.shape[0], values.shape[1] + 1):
        raise ValueError('Unexpected logits or token shape')
    if not np.isfinite(values).all():
        raise ValueError('Non-finite model logits')
    generated = allowed[values.argmax(axis=-1)]
    if not np.array_equal(generated, ids[:, 1:]):
        raise ValueError('Captured logits do not produce saved model tokens')
    # The final two available adjacent logit vectors at t are used to predict
    # one token beyond t. No future vector participates in that prediction.
    trend = np.subtract(np.add(values[:, 1:-1], values[:, 1:-1]), values[:, :-2])
    predictions = allowed[trend.argmax(axis=-1)]
    expected = ids[:, 3:]
    repeat = ids[:, 2:-1]
    return [dict(row=i, positions=len(expected[i]),
                 trend_hits=int(np.count_nonzero(predictions[i] == expected[i])),
                 repeat_hits=int(np.count_nonzero(repeat[i] == expected[i])))
            for i in range(ids.shape[0])]


def check(output):
    result = json.loads((output / 'result.json').read_text())
    assert result['status'] == 'completed' and result['stage'] == 'logit-trend-signal'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['loads']) == 2
    for load in result['loads']:
        assert load['exact'] and load['outputs'] == load['reference_outputs']
        assert load['captures_before'] == load['captures_after'] and load['fc_out_bound']
        assert load['route']['route'] == 'single-graph' and load['capture_calls'] == load['count'] - 1
        assert load['route']['graph']['all_kv_fp32']
        assert load['analysis'] == analyze(load['logits'], load['token_ids'], result['allowed_ids'])
    print(json.dumps(dict(offline_check='PASS', decision='INCONCLUSIVE',
                          limitation='Instrumented target-only signal analysis; no Draft timing or performance result'), indent=2))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTORCH_TUNABLEOP_ENABLED'] = '0'
    for key, name in dict(XDG_CACHE_HOME='xdg', XDG_CONFIG_HOME='config', TORCH_HOME='torch',
                          TORCH_EXTENSIONS_DIR='extensions', TORCHINDUCTOR_CACHE_DIR='inductor',
                          TRITON_CACHE_DIR='triton', MIOPEN_USER_DB_PATH='miopen',
                          MIOPEN_CUSTOM_CACHE_DIR='miopen', TMPDIR='tmp').items():
        folder = output / 'cache' / name
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    sys.pycache_prefix = str(output / 'cache' / 'python')
    result = dict(status='running', stage='logit-trend-signal', decision='INCONCLUSIVE', loads=[],
                  limitation='Instrumented target-only signal analysis; no Draft timing or performance result')

    def save():
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')

    save()
    try:
        import torch
        from submission.solution import Solution
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('Real HIP DCU required')
        device = torch.device('cuda:0')
        properties = torch.cuda.get_device_properties(device)
        if not getattr(properties, 'gcnArchName', '').startswith('gfx936'):
            raise RuntimeError('Expected gfx936')
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.cuda, 'tunable'):
            torch.cuda.tunable.enable(False)
            torch.cuda.tunable.tuning_enable(False)
        subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', BASE, 'HEAD'], check=True)
        git = lambda *args: subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()
        cases_path = ROOT / 'public_test_data/public_cases.json'
        result['identity'] = dict(commit=git('rev-parse', 'HEAD'), status=git('status', '--short'),
                                  integration_base=BASE, torch=torch.__version__, hip=torch.version.hip,
                                  device=str(properties), public_cases_sha256=sha(cases_path),
                                  computation_sha256={name: sha(ROOT / name) for name in SOURCES})
        cases = json.loads(cases_path.read_text())['loads']
        solution = Solution(str(ROOT / 'progen2/checkpoints/progen2-medium'),
                            str(ROOT / 'progen2/tokenizer.json'), str(device))
        result['precision'] = dict(parameters_fp32=all(p.dtype == torch.float32 for p in solution.model.parameters()),
                                   tf32=torch.backends.cuda.matmul.allow_tf32,
                                   matmul=torch.get_float32_matmul_precision())
        if not result['precision']['parameters_fp32'] or result['precision']['tf32']:
            raise ValueError('Expected FP32 parameters and TF32 disabled')
        result['allowed_ids'] = solution.allowed_ids.cpu().tolist()
        save()
        for load in cases:
            batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
            if batch not in (4, 8) or length != 32:
                continue
            solution.reset()
            solution.generate(load['warmup_prefixes'], count)
            solution.reset()
            torch.cuda.synchronize(device)
            if 'loaded_libraries' not in result['identity']:
                maps = Path('/proc/self/maps').read_text()
                libs = sorted({line.split()[-1] for line in maps.splitlines() if '/' in line and
                               any(x in line for x in ('rocblas', 'hipblas', 'progen_mlp_native'))})
                result['identity']['loaded_libraries'] = [dict(path=p, sha256=sha(p)) for p in libs]
                loaded = {}
                for module in list(sys.modules.values()):
                    source = getattr(module, '__file__', None)
                    if source:
                        path = Path(source).resolve()
                        if path.suffix == '.py' and path.is_relative_to(ROOT):
                            loaded[str(path.relative_to(ROOT))] = sha(path)
                result['identity']['loaded_project_modules_sha256'] = dict(sorted(loaded.items()))
                save()
            logits_buffer = torch.empty((batch, count - 1, len(result['allowed_ids'])),
                                        dtype=torch.float32, device=device)
            original = solution._graph
            if original is None:
                raise ValueError('Warmup did not capture a Graph')
            capture = CaptureGraph(original, solution, logits_buffer)
            before = solution._capture_count
            solution._graph = capture
            try:
                outputs = solution.generate(load['prefixes'], count)
                torch.cuda.synchronize(device)
            finally:
                solution._graph = original
            tokens = solution._tokens[:, :count].cpu().tolist()
            logits = logits_buffer.cpu().tolist()
            fc_bound = (getattr(solution, '_fc_out_enabled', False) and
                        len(solution._joined_parts) == len(solution._fixed_fc_out) > 0 and
                        all(parts['fc_out'] is fn for parts, fn in zip(solution._joined_parts, solution._fixed_fc_out)))
            row = dict(id=load['id'], count=count, outputs=outputs, reference_outputs=load['reference_outputs'],
                       exact=outputs == load['reference_outputs'], capture_calls=capture.calls,
                       captures_before=before, captures_after=solution._capture_count,
                       route=solution.route_diagnostics(), fc_out_bound=fc_bound,
                       token_ids=tokens, logits=logits, analysis=analyze(logits, tokens, result['allowed_ids']))
            result['loads'].append(row)
            save()
            print('LOGIT_TREND', load['id'], 'exact=', row['exact'], 'per_row=', row['analysis'], flush=True)
            if not row['exact'] or before != solution._capture_count or not fc_bound:
                raise ValueError('Target Token, Graph capture or route gate failed')
        result['status'] = 'completed'
        save()
        check(output)
    except BaseException as error:
        result.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--check', type=Path)
    args = parser.parse_args()
    check(args.check) if args.check else run(args.output.resolve())
