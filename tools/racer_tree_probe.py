#!/usr/bin/env python3
"""Load2 FP32 tree correctness and fixed-work cost probe, not generation."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.racer_gate0 import BASE, capture, execution_identity, sha, write
from tools.racer_tree_probe_core import prepare_tree, tensors_for_trees, verify


def run(output):
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.update(TOKENIZERS_PARALLELISM='false', PYTORCH_TUNABLEOP_ENABLED='0',
                      PYTORCH_TUNABLEOP_TUNING='0')
    for key, folder in dict(XDG_CACHE_HOME='xdg', XDG_CONFIG_HOME='config', TORCH_HOME='torch',
                            TORCH_EXTENSIONS_DIR='extensions', TORCHINDUCTOR_CACHE_DIR='inductor',
                            TRITON_CACHE_DIR='triton', MIOPEN_USER_DB_PATH='miopen',
                            MIOPEN_CUSTOM_CACHE_DIR='miopen', TMPDIR='tmp').items():
        path = output / 'cache' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    (output / 'cache/config/miopen/miopen-lockfiles').mkdir(parents=True, exist_ok=True)
    sys.pycache_prefix = str(output / 'cache/python')
    result = dict(status='running', decision='INCONCLUSIVE', samples=[],
                  scope='Fixed Load2 snapshot; no KV commit or complete generation performance',
                  budget=32, breadth=8, prior_offline_batch_rounds=141,
                  cost_ratio_screen_limit=256 / 141,
                  limitations=['Screen limit uses the optimistic prior offline 256/141 advancement ratio.',
                    'Snapshot tree is at 32 generated tokens; it does not represent all rounds.',
                    'Tree mask construction, candidate generation, KV commit and scheduling are outside timing.',
                    'Tree time includes prediction download; baseline Graph time is device-resident.',
                    'Different FP32 implementations and shapes require exact argmax checks.'])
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
        names = ('submission/solution.py', 'fc_out_integration/solution.py', 'tools/racer_gate0.py',
                 'tools/racer_gate0_logic.py', 'tools/racer_tree_probe.py', 'tools/racer_tree_probe_core.py')
        result['identity'] = dict(commit=commit, integration_base=BASE, torch=torch.__version__,
            hip=torch.version.hip, device=str(props), arch=props.gcnArchName,
            sources={name: sha(ROOT / name) for name in names})
        solution = Solution(str(ROOT / 'progen2/checkpoints/progen2-medium'),
                            str(ROOT / 'progen2/tokenizer.json'), 'cuda:0')
        result['precision'] = dict(parameters_fp32=all(p.dtype == torch.float32 for p in solution.model.parameters()),
                                   matmul=torch.get_float32_matmul_precision(),
                                   tf32=torch.backends.cuda.matmul.allow_tf32)
        if not result['precision']['parameters_fp32']:
            raise RuntimeError('Model parameters are not FP32')
        cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']
        load = next(row for row in cases if row['batch_size'] == 8 and row['prefix_tokens'] == 32
                    and row['new_tokens'] == 256)
        print('CAPTURE_LOAD2_TRAJECTORY', flush=True)
        with (output / 'capture.jsonl').open('w', encoding='utf-8') as journal:
            trajectories = capture(solution, load['prefixes'], 33, torch, journal)
        write(output / 'capture.json', trajectories)
        contexts = [row['prompt'] + row['generated'][:32] for row in trajectories]
        roots = [row['generated'][32] for row in trajectories]
        trees = []
        for row, root in zip(trajectories, roots):
            adjacency = {}
            for token, ranking in zip(row['prompt'], row['prompt_rankings']):
                adjacency[token] = ranking
            for token, ranking in zip(row['generated'][:32], row['generated_rankings'][:32]):
                adjacency[token] = ranking
            trees.append(prepare_tree(root, adjacency))
        result['trees'] = trees
        result['contexts'] = contexts
        write(output / 'result.json', result)
        batch, prefix_length, capacity = 8, len(contexts[0]), 288
        if prefix_length != 64:
            raise ValueError('Expected frozen snapshot at position 64')
        with torch.cuda.device(solution.device), torch.inference_mode(), solution._math():
            prefill = solution.model(input_ids=torch.tensor(contexts, dtype=torch.long, device=solution.device),
                                     use_cache=True, return_dict=True)
            choices = solution.allowed_ids[prefill.logits[:, -1].index_select(-1, solution.allowed_ids).argmax(-1)]
            if choices.cpu().tolist() != roots:
                raise ValueError('Snapshot prefill roots differ from collected trajectory')
            shape = (batch, solution.heads, capacity + 32, solution.head_width)
            keys = [torch.full(shape, 0.125, dtype=torch.float32, device=solution.device) for _ in solution.blocks]
            values = [torch.full_like(key, 0.125) for key in keys]
            for layer, (key, value) in enumerate(prefill.past_key_values):
                keys[layer][:, :, :prefix_length].copy_(key)
                values[layer][:, :, :prefix_length].copy_(value)
            tokens, positions, mask = tensors_for_trees(trees, prefix_length, capacity, torch, solution.device)
            eager = verify(solution, tokens, positions, mask, keys, values, capacity)
            eager_cpu = eager.cpu().tolist()
            result['eager'] = [row[:len(tree['tokens'])] for row, tree in zip(eager_cpu, trees)]
            write(output / 'result.json', result)
            # Independent sequential model forward along every tree path.
            sequential = []
            for row, tree in enumerate(trees):
                print('CHECK_TREE_ROW', row, 'NODES', len(tree['tokens']), flush=True)
                pre = solution.model(input_ids=torch.tensor([contexts[row]], dtype=torch.long, device=solution.device),
                                     use_cache=True, return_dict=True)
                pasts = []
                predictions = []
                for token, parent in zip(tree['tokens'], tree['parents']):
                    past = pre.past_key_values if parent == -1 else pasts[parent]
                    out = solution.model(input_ids=torch.tensor([[token]], dtype=torch.long, device=solution.device),
                                         past_key_values=past, use_cache=True, return_dict=True)
                    value = solution.allowed_ids[out.logits[:, -1].index_select(-1, solution.allowed_ids).argmax(-1)]
                    predictions.append(int(value.item()))
                    pasts.append(out.past_key_values)
                sequential.append(predictions)
                result['sequential'] = sequential
                write(output / 'result.json', result)
                if predictions != result['eager'][row]:
                    raise ValueError('Tree versus sequential argmax mismatch at row ' + str(row))
            del pre, pasts, out
            stream = torch.cuda.Stream(device=solution.device)
            stream.wait_stream(torch.cuda.current_stream(solution.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    verify(solution, tokens, positions, mask, keys, values, capacity)
            torch.cuda.current_stream(solution.device).wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            print('CAPTURE_TREE_GRAPH', flush=True)
            with torch.cuda.graph(graph):
                graph_result = verify(solution, tokens, positions, mask, keys, values, capacity)
            graph.replay()
            tree_out = graph_result.cpu().tolist()
            result['graph'] = [row[:len(tree['tokens'])] for row, tree in zip(tree_out, trees)]
            write(output / 'result.json', result)
            if result['graph'] != result['eager']:
                raise ValueError('Graph versus eager tree mismatch')

            solution._fc_request_tokens = 256
            solution._allocate(batch, capacity)
            solution._capture()
            print('CHECK_AND_TIME_SINGLE_AND_TREE_GRAPHS', flush=True)

            def reset_single():
                solution._visible.zero_()
                solution._visible[:prefix_length].fill_(True)
                solution._position.fill_(prefix_length)
                solution._counter.fill_(1)
                solution._input.copy_(torch.tensor(roots, dtype=torch.long, device=solution.device).view(batch, 1))
                for layer, (key, value) in enumerate(prefill.past_key_values):
                    solution._keys[layer][:, :, :prefix_length].copy_(key)
                    solution._values[layer][:, :, :prefix_length].copy_(value)

            reset_single()
            solution._graph.replay()
            control = solution._tokens[:, 1].cpu().tolist()
            result['single_graph_predictions'] = control
            result['root_exact'] = control == [row[0] for row in sequential]
            write(output / 'result.json', result)
            if not result['root_exact']:
                raise ValueError('Integration Graph differs from sequential root predictions')
            # Synchronized wall time, fixed work. Prepare/reset is outside sample.
            for mode in ('single', 'tree', 'tree', 'single', 'single', 'tree', 'tree', 'single'):
                if mode == 'single':
                    reset_single()
                torch.cuda.synchronize()
                started = time.perf_counter()
                if mode == 'single':
                    solution._graph.replay()
                    torch.cuda.synchronize()
                else:
                    graph.replay()
                    observed = graph_result.cpu().tolist()
                elapsed = time.perf_counter() - started
                if mode == 'single':
                    exact = solution._tokens[:, 1].cpu().tolist() == control
                else:
                    exact = [row[:len(tree['tokens'])] for row, tree in zip(observed, trees)] == sequential
                result['samples'].append(dict(mode=mode, wall_s=elapsed, exact=exact))
                write(output / 'result.json', result)
                if not exact:
                    raise ValueError('Timed tree replay changed predictions')
            averages = {mode: statistics.mean(item['wall_s'] for item in result['samples'] if item['mode'] == mode)
                        for mode in ('single', 'tree')}
            ratio = averages['tree'] / averages['single']
            result['comparison'] = dict(mean_wall_s=averages, ratio=ratio,
                snapshot_below_optimistic_limit=ratio < result['cost_ratio_screen_limit'])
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
    if result['status'] != 'completed':
        raise ValueError('Incomplete or failed probe; inspect run.log and result.json')
    assert result['precision'] == dict(parameters_fp32=True, matmul='highest', tf32=False)
    assert result['budget'] == 32 and result['breadth'] == 8
    assert len(result['trees']) == len(result['contexts']) == 8
    assert result['eager'] == result['sequential'] == result['graph']
    assert all(len(row) == len(tree['tokens']) for row, tree in zip(result['eager'], result['trees']))
    assert result['root_exact'] and result['single_graph_predictions'] == [row[0] for row in result['sequential']]
    assert [s['mode'] for s in result['samples']] == ['single', 'tree', 'tree', 'single'] * 2
    assert all(s['exact'] and s['wall_s'] > 0 for s in result['samples'])
    means = {mode: statistics.mean(s['wall_s'] for s in result['samples'] if s['mode'] == mode)
             for mode in ('single', 'tree')}
    assert result['comparison']['mean_wall_s'] == means
    assert result['comparison']['ratio'] == means['tree'] / means['single']
    assert result['comparison']['snapshot_below_optimistic_limit'] == (means['tree'] / means['single'] < 256 / 141)
    print('OFFLINE_CHECK=PASS; fixed snapshot only; no complete-generation or speedup claim')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--check', type=Path)
    args = parser.parse_args()
    check(args.check) if args.check else run(args.output)
