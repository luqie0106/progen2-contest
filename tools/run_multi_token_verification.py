#!/usr/bin/env python3
"""Real-gfx936 B1 or four-load screen, plus offline evidence checking.

Production candidate paths compare references only after generate returns.
The explicit oracle-bound diagnostic uses references to measure perfect-draft headroom.
The full stage follows the accepted B1 signal, with independent-row validation.
"""
import argparse
import hashlib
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
BASE_SHA = '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2'
LEGACY_REAL_BASE_SHA = '2ba9c3a83f5585c1a90fee70ff471f9ba1c053f6'
REAL_BASE_SHA = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(path):
    result = json.loads((path / 'result.json').read_text())
    if result['status'] != 'completed':
        raise ValueError('Incomplete/failed screen. Inspect result.json and run.log')
    stage = result.get('stage')
    allowed_bases = ((REAL_BASE_SHA, LEGACY_REAL_BASE_SHA) if stage in ('real-history', 'real-b2', 'embedding-probe', 'embedding-control-only')
                     else (REAL_BASE_SHA,) if stage == 'real-backoff' else (BASE_SHA,))
    assert result['identity']['integration_base'] in allowed_bases
    if result.get('stage') == 'real-backoff':
        from tools.multi_token_backoff import check_backoff
        print(json.dumps(check_backoff(result), indent=2))
        return
    if result.get('stage') == 'real-b2':
        from tools.multi_token_b2 import check_b2
        print(json.dumps(check_b2(result), indent=2))
        return
    if result.get('stage') == 'embedding-control-only':
        from tools.multi_token_embedding import check_resume
        print(json.dumps(check_resume(path, result), indent=2))
        return
    if result.get('stage') == 'embedding-probe':
        from tools.multi_token_embedding import check_embedding
        print(json.dumps(check_embedding(result), indent=2))
        return
    if result.get('stage') == 'real-history':
        from tools.multi_token_real import check_real
        print(json.dumps(check_real(result), indent=2))
        return
    if result.get('stage') == 'compute-wide':
        from tools.multi_token_compute import check_compute
        print(json.dumps(check_compute(result), indent=2))
        return
    if result.get('stage') == 'draft-history':
        from tools.multi_token_draft import check_draft
        print(json.dumps(check_draft(result), indent=2))
        return
    if result.get('stage') == 'oracle-bound':
        from tools.multi_token_oracle import check_oracle
        print(json.dumps(check_oracle(result), indent=2))
        return
    if result.get('stage') == 'parallel-probe':
        from tools.multi_token_parallel import check_parallel
        print(json.dumps(check_parallel(result), indent=2))
        return
    if result.get('stage') in ('graph-buckets', 'history-cache'):
        from tools.multi_token_buckets import check_buckets
        print(json.dumps(check_buckets(result), indent=2))
        return
    if result.get('stage') == 'adaptive':
        from tools.multi_token_adaptive import check_adaptive
        print(json.dumps(check_adaptive(result), indent=2))
        return
    if result.get('stage') in ('recovery', 'compact-repeat'):
        from tools.multi_token_recovery import check_recovery
        print(json.dumps(check_recovery(result), indent=2))
        return
    if result.get('stage') == 'probe':
        from tools.multi_token_probe import check_probe
        print(json.dumps(check_probe(result), indent=2))
        return
    if result.get('stage') == 'full':
        from tools.multi_token_full import check_full
        print(json.dumps(check_full(result), indent=2))
        return
    assert len(result['position_checks']) == 3
    assert all(row['exact'] for row in result['position_checks'])
    assert result['precision']['matmul'] == 'highest'
    assert result['precision']['tf32'] is False
    assert result['precision']['parameters_fp32'] is True
    assert {row['k'] for row in result['screen'] if row['side'] == 'C'} == {4, 8, 16}
    assert {row['k'] for row in result['diagnostics']} == {4, 8, 16}
    assert len(result['control_diagnostic']['decode_step_stream_ms']) == 255
    for row in result['screen'] + result['alternating']:
        assert row['exact'] and row['time_s'] > 0
        assert row['outputs'] == result['reference']
        if row['side'] == 'C':
            metrics = row['metrics']
            iterations = metrics['iterations']
            assert metrics['kv_fp32'] and metrics['generated'] == 256
            assert metrics['logical_kv_length'] == 287
            assert sum(x['advanced'] for x in iterations) == 255
            for item in iterations:
                assert 0 <= item['accepted'] <= item['candidates'] <= row['k']
                assert item['advanced'] == item['accepted'] + 1
            assert all(b['logical_kv_length'] == a['logical_kv_length'] + b['advanced']
                       for a, b in zip(iterations, iterations[1:]))
    for row in result['diagnostics']:
        assert row['exact'] and row['metrics']['kv_fp32']
        assert sum(x['advanced'] for x in row['metrics']['iterations']) == 255
    for row in result['summaries']:
        assert row['verification_calls'] + row['fallback_calls'] == row['iterations']
        if row['verification_calls']:
            assert row['verification_cost_ratio'] > 0
            assert abs(row['effective_speedup'] * row['verification_cost_ratio']
                       - row['mean_verification_advanced']) < 1e-9
    print(json.dumps(dict(offline_check='PASS', decision=result['decision'],
                         summaries=result['summaries'],
                         scope='B1 only. B8 and four-load validation pending.'), indent=2))


def summarize(metrics, original_step_ms):
    iterations = metrics['iterations']
    verification = [row for row in iterations if row['candidates']]
    misses = [row for row in iterations if not row['candidates']]

    def mean(rows, key):
        return statistics.mean(row[key] for row in rows) if rows else None

    cost = mean(verification, 'model_stream_ms')
    ratio = cost / original_step_ms if cost is not None else None
    advanced = mean(verification, 'advanced')
    return dict(iterations=len(iterations), verification_calls=len(verification),
        fallback_calls=len(misses), original_decode_calls=255,
        mean_accepted_candidates=mean(iterations, 'accepted'),
        mean_tokens_advanced=mean(iterations, 'advanced'),
        mean_verification_candidates=mean(verification, 'candidates'),
        mean_verification_accepted=mean(verification, 'accepted'),
        mean_verification_advanced=advanced, mean_verification_stream_ms=cost,
        original_graph_step_stream_ms=original_step_ms, verification_cost_ratio=ratio,
        effective_speedup=advanced / ratio if ratio else None,
        mean_lookup_wall_s=mean(iterations, 'lookup_wall_s'),
        total_lookup_wall_s=sum(row['lookup_wall_s'] for row in iterations),
        total_download_sync_wall_s=sum(row['download_sync_wall_s'] for row in iterations),
        total_management_enqueue_wall_s=sum(row['management_enqueue_wall_s'] for row in iterations),
        mean_miss_iteration_wall_s=mean(misses, 'iteration_wall_s'),
        mean_miss_model_stream_ms=mean(misses, 'model_stream_ms'),
        mean_commit_stream_interval_ms=mean(iterations, 'commit_stream_interval_ms'),
        phases=metrics['phases'])


def run(output, stage='b1', probe_trace=False, prior_recovery_run=None, prior_bucket_run=None, oracle_wide=False, probe_wide=False, prior_embedding_run=None):
    # Reproduce the official one-thread/FP32 settings, with all new caches under
    # this run. public_test.configure_runtime writes inside the repo, so the
    # driver sets its equivalent environment here before importing Torch.
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTORCH_TUNABLEOP_ENABLED'] = '0'
    for key, folder in dict(XDG_CACHE_HOME='xdg', XDG_CONFIG_HOME='config', TORCH_HOME='torch',
                            TORCH_EXTENSIONS_DIR='extensions', TORCHINDUCTOR_CACHE_DIR='inductor',
                            TRITON_CACHE_DIR='triton', MIOPEN_USER_DB_PATH='miopen',
                            MIOPEN_CUSTOM_CACHE_DIR='miopen', TMPDIR='tmp').items():
        directory = output / 'cache' / folder
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    sys.pycache_prefix = str(output / 'cache' / 'python')
    result = dict(status='running', stage=stage, decision='INCONCLUSIVE', position_checks=[],
                  screen=[], alternating=[], diagnostics=[], summaries=[],
                  scope='Gate 0/1 B1. Gate 2/3 require a positive B1 signal.',
                  rules='docs/SUBMISSION.md section 5 and docs/INTERFACE.md sections 4/5',
                  timing='Synchronized complete generate return, reset outside timer. Diagnostic event calls separate.',
                  limitations=['Verification KV staging is included in model time.',
                               'Stream event intervals include stream idle/host dispatch gaps.',
                               'CPU lookup requires a prediction download each iteration.'])
    if stage == 'oracle-bound':
        result.update(diagnostic_only=True, production_eligible=False)

    def save():
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')

    save()
    try:
        import torch
        import public_test as contest
        from multi_token_verification.solution import Solution, Control
        if stage in ('draft-history', 'compute-wide', 'real-history', 'real-b2', 'real-backoff', 'embedding-probe'):
            from multi_token_verification.recovery import Solution
        if stage in ('full', 'probe'):
            from multi_token_verification.batched import Solution
        if stage in ('recovery', 'compact-repeat', 'adaptive', 'graph-buckets', 'history-cache', 'oracle-bound'):
            from multi_token_verification.recovery import Solution
        from tools.bench_joined_gemm_inductor import precision_state

        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('A real HIP DCU is required')
        device = torch.device('cuda:0')
        properties = torch.cuda.get_device_properties(device)
        arch = getattr(properties, 'gcnArchName', '')
        if not arch.startswith('gfx936'):
            raise RuntimeError('Expected gfx936, found ' + str(properties))
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.cuda, 'tunable'):
            torch.cuda.tunable.enable(False)
            torch.cuda.tunable.tuning_enable(False)
        computation_sources = ['submission/solution.py', 'long_kv_attention/solution.py',
                               'multi_token_verification/solution.py',
                                'multi_token_verification/lookup.py', 'multi_token_verification/batched.py']
        if stage == 'probe':
            computation_sources.append('tools/multi_token_probe.py')
        if stage == 'draft-history':
            computation_sources.extend(['tools/multi_token_draft.py', 'multi_token_verification/history.py',
                                        'multi_token_verification/recovery.py', 'multi_token_verification/adaptive.py'])
        if stage == 'compute-wide':
            computation_sources.extend(['tools/multi_token_compute.py', 'tools/multi_token_oracle.py',
                                        'multi_token_verification/recovery.py', 'multi_token_verification/adaptive.py'])
        if stage in ('real-history', 'real-b2', 'real-backoff', 'embedding-probe', 'embedding-control-only'):
            computation_sources.extend(['tools/multi_token_real.py', 'multi_token_verification/history.py',
                                        'multi_token_verification/recovery.py', 'multi_token_verification/adaptive.py',
                                        'multi_token_verification/fallback.py',
                                        'load14_load23_scoped/solution.py', 'load23_scoped/solution.py',
                                        'load23_joined/solution.py', 'load23_attention/solution.py',
                                        'cap288_effective_length/solution.py', 'mlp_native/native.cpp',
                                        'fc_out_integration/solution.py', 'fc_out_full/fc_callable.py',
                                        'fc_out_splitk4/kernel.py', 'load23_subset/config.py'])
        if stage in ('embedding-probe', 'embedding-control-only'):
            computation_sources.append('tools/multi_token_embedding.py')
        if stage == 'real-b2':
            computation_sources.append('tools/multi_token_b2.py')
        if stage == 'real-backoff':
            computation_sources.append('tools/multi_token_backoff.py')
        if stage in ('recovery', 'compact-repeat', 'adaptive', 'graph-buckets', 'history-cache', 'oracle-bound'):
            computation_sources.append('multi_token_verification/recovery.py')
        if stage == 'oracle-bound':
            computation_sources.extend(['tools/multi_token_oracle.py', 'mlp_native/native.cpp'])
        if stage in ('adaptive', 'graph-buckets', 'history-cache', 'oracle-bound'):
            computation_sources.append('multi_token_verification/adaptive.py')
        if stage == 'history-cache':
            computation_sources.append('multi_token_verification/history.py')
        if stage == 'parallel-probe':
            computation_sources.extend(['multi_token_verification/parallel.py', 'tools/multi_token_parallel.py',
                'attention_cap288/solution.py', 'attention_cap288/kernel.py',
                'graph_dataflow_compiled_tail/solution.py', 'graph_dataflow_fusion/solution.py',
                'graph_dataflow_fusion/kernel.py', 'cross_module_gemm/solution.py',
                'joined_gemm_inductor/solution.py', 'compiled_decode_tail/probe.py',
                'mlp_native/native.cpp', 'mlp_native_decode_only/core.py',
                'tools/bench_joined_gemm_inductor.py'])
        result['identity'] = dict(commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
            status=git('status', '--short'), integration_base=REAL_BASE_SHA if stage in ('real-history', 'real-b2', 'real-backoff', 'embedding-probe', 'embedding-control-only') else BASE_SHA,
            torch=torch.__version__, hip=torch.version.hip, device=str(properties), arch=arch,
            computation_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in computation_sources})
        subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor',
                        REAL_BASE_SHA if stage in ('real-history', 'real-b2', 'real-backoff', 'embedding-probe', 'embedding-control-only') else BASE_SHA, 'HEAD'], check=True)
        cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
        load = next(row for row in cases if row['batch_size'] == 1)
        prefixes, warmup = load['prefixes'], load['warmup_prefixes']
        count = int(load['new_tokens'])
        result['reference'] = load['reference_outputs']
        if stage == 'embedding-control-only':
            from tools.multi_token_embedding import prepare_resume, matched_controls
            prepare_resume(prior_embedding_run, output, ROOT, result, cases)
            save()
            matched_controls(cases, result, save, torch, ROOT, device)
            result['status'] = 'completed'
            save()
            check(output)
            return
        if stage in ('real-history', 'real-b2', 'real-backoff', 'embedding-probe'):
            from tools.multi_token_real import control_screen
            control_cases = ([row for row in cases if row['batch_size'] == 4
                              and row['prefix_tokens'] == 32 and row['new_tokens'] == 512]
                             if stage == 'real-b2' else cases)
            control_screen(control_cases, result, save, torch, ROOT, device)
        solution = Solution(str(ROOT / 'progen2/checkpoints/progen2-medium'),
                            str(ROOT / 'progen2/tokenizer.json'), str(device))
        result['precision'] = dict(matmul=torch.get_float32_matmul_precision(),
            tf32=torch.backends.cuda.matmul.allow_tf32,
            parameters_fp32=all(p.dtype == torch.float32 for p in solution.model.parameters()),
            state=precision_state(torch))
        assert result['precision']['parameters_fp32']
        if stage not in ('probe', 'recovery', 'compact-repeat', 'adaptive', 'graph-buckets', 'history-cache', 'parallel-probe', 'oracle-bound', 'draft-history', 'compute-wide', 'real-history', 'real-b2', 'real-backoff', 'embedding-probe'):
            solution.prepare_verifier(16)
        # Record actual loaded libraries once, outside all timed intervals.
        from tools.run_storage import set_run_permissions
        maps = Path('/proc/self/maps').read_text()
        libraries = sorted({line.split()[-1] for line in maps.splitlines()
                            if '/' in line and any(key in line for key in ('rocblas', 'hipblas', 'progen_mlp_native'))})
        result['identity']['loaded_libraries'] = [dict(path=name, sha256=file_sha(name)) for name in libraries]
        save()
        if stage == 'real-backoff':
            from tools.multi_token_backoff import backoff_screen
            backoff_screen(solution, cases, result, save, torch)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'real-b2':
            from tools.multi_token_b2 import b2_screen
            b2_screen(solution, cases, result, save, torch)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'embedding-probe':
            import gc
            from tools.multi_token_real import real_screen
            from tools.multi_token_embedding import matched_controls
            solution.embedding_probe = True
            real_screen(solution, cases, result, save, torch)
            del solution
            gc.collect()
            torch.cuda.empty_cache()
            matched_controls(cases, result, save, torch, ROOT, device)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'real-history':
            from tools.multi_token_real import real_screen
            real_screen(solution, cases, result, save, torch)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'compute-wide':
            from tools.multi_token_compute import compute_screen
            compute_screen(solution, cases, result, save, torch)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'draft-history':
            from tools.multi_token_draft import draft_screen
            draft_screen(solution, cases, result, save, torch)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'oracle-bound':
            from tools.multi_token_oracle import oracle_screen
            oracle_screen(solution, cases, result, save, torch, contest, wide=oracle_wide)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'parallel-probe':
            from tools.multi_token_parallel import parallel_screen
            parallel_screen(solution, cases, result, save, torch, contest)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage in ('graph-buckets', 'history-cache'):
            from tools.multi_token_buckets import bucket_screen
            bucket_screen(solution, cases, result, save, torch, contest, prior_bucket_run)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'adaptive':
            from tools.multi_token_adaptive import adaptive_screen
            adaptive_screen(solution, cases, result, save, torch, contest)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage in ('recovery', 'compact-repeat'):
            from tools.multi_token_recovery import recovery_screen
            recovery_screen(solution, cases, result, save, torch, contest, prior_recovery_run)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'probe':
            from tools.multi_token_probe import probe_screen
            probe_screen(solution, cases, result, save, torch, output, probe_trace, wide=probe_wide)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return
        if stage == 'full':
            from tools.multi_token_full import full_screen
            full_screen(solution, cases, result, save, torch, contest)
            result['status'] = 'completed'
            save()
            set_run_permissions(output)
            check(output)
            return

        def generate(side, values, k=4):
            solution.candidate_k = k
            function = Control.generate if side == 'A' else Solution.generate
            return function(solution, values, count)

        def measured(side, k=4):
            solution.reset()
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            outputs = generate(side, prefixes, k)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            outputs = contest.validate_outputs(outputs, 1, count)
            row = dict(side=side, k=k if side == 'C' else None, time_s=elapsed,
                       tokens_per_s=count / elapsed, outputs=outputs,
                       exact=outputs == result['reference'])
            if side == 'C':
                row['metrics'] = solution.take_metrics()
            print(f'{side} K={row["k"]} time={elapsed:.6f}s exact={row["exact"]}', flush=True)
            return row

        # One warmup per path, with different request inputs. No reference is
        # ever passed to candidate construction, generate, or precompilation.
        generate('A', warmup)
        for k in (4, 8, 16):
            generate('C', warmup, k)

        # Full B1 output gate and synchronized first screen share the same calls.
        for side, k in (('A', 4), ('C', 4), ('C', 8), ('C', 16)):
            row = measured(side, k)
            result['screen'].append(row)
            save()
            if not row['exact']:
                raise ValueError('Full B1 Token gate failed')
        baseline_s = result['screen'][0]['time_s']

        # Teacher-forced, real-model alignment checks. The forced candidates
        # come from the current prompt, and the sequential control computes its
        # own argmax. Existing generated/answer tokens are never proposals.
        encoded = solution.tokenizer.encode(prefixes[0]).ids
        with torch.inference_mode(), solution._math():
            prefill = solution.model(input_ids=torch.tensor([encoded], dtype=torch.long, device=device),
                                     use_cache=True, return_dict=True)
            logits = prefill.logits[:, -1].index_select(-1, solution.allowed_ids)
            pending = int(solution.allowed_ids[logits.argmax(dim=-1)].item())
            del prefill
            for k in (4, 8, 16):
                forced = [pending] + encoded[-k:]
                inputs = torch.tensor([forced], dtype=torch.long, device=device)
                parallel = solution._verify(inputs, len(encoded))[0].cpu().tolist()
                solution._position.fill_(len(encoded))
                solution._counter.zero_()
                solution._visible.zero_()
                solution._visible[:len(encoded)].fill_(True)
                sequential = []
                for i, token in enumerate(forced):
                    solution._input.fill_(token)
                    solution._step()
                    sequential.append(int(solution._tokens[0, i].item()))
                row = dict(k=k, exact=parallel == sequential,
                           parallel=parallel, sequential=sequential, forced_inputs=forced)
                result['position_checks'].append(row)
                save()
                if not row['exact']:
                    raise ValueError('Parallel/sequential FP32 argmax differs')
            solution.reset()

        # Separate instrumented A pass. Events bracket actual Graph replays and
        # prefill without changing the timed A/C screen above.
        original_graph = solution._graph
        graph_events = []
        prefill_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

        class TimedGraph:
            def replay(self):
                pair = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                pair[0].record()
                original_graph.replay()
                pair[1].record()
                graph_events.append(pair)

        before = solution.model.register_forward_pre_hook(lambda *_: prefill_events[0].record())
        after = solution.model.register_forward_hook(lambda *_: prefill_events[1].record())
        solution._graph = TimedGraph()
        try:
            outputs = generate('A', prefixes)
            torch.cuda.synchronize(device)
            assert outputs == result['reference']
        finally:
            solution._graph = original_graph
            before.remove()
            after.remove()
        steps = [a.elapsed_time(b) for a, b in graph_events]
        original_step_ms = statistics.mean(steps)
        result['control_diagnostic'] = dict(prefill_stream_ms=prefill_events[0].elapsed_time(prefill_events[1]),
                                            decode_step_stream_ms=steps, exact=True)
        for k in (4, 8, 16):
            solution.profile_iterations = True
            outputs = generate('C', prefixes, k)
            metrics = solution.take_metrics()
            solution.profile_iterations = False
            row = dict(k=k, exact=outputs == result['reference'], metrics=metrics)
            result['diagnostics'].append(row)
            summary = summarize(metrics, original_step_ms)
            measured_row = next(row for row in result['screen'] if row['side'] == 'C' and row['k'] == k)
            measured_s = measured_row['time_s']
            summary.update(k=k, full_generation_time_s=measured_s,
                           baseline_full_generation_s=baseline_s,
                           measured_phases=measured_row['metrics']['phases'],
                           full_generation_reduction_percent=100 * (1 - measured_s / baseline_s))
            result['summaries'].append(summary)
            save()
            if not row['exact']:
                raise ValueError('Diagnostic output gate failed')

        fastest = min(result['summaries'], key=lambda row: row['full_generation_time_s'])
        result['promotion_rule'] = 'B1 first screen >=2% reduction, then two A/C alternating pairs both faster. B8 remains pending.'
        if fastest['full_generation_reduction_percent'] >= 2:
            k = fastest['k']
            for side in ('A', 'C', 'C', 'A'):
                row = measured(side, k)
                result['alternating'].append(row)
                save()
                if not row['exact']:
                    raise ValueError('Alternating full B1 Token gate failed')
            a1, c1, c2, a2 = result['alternating']
            result['b1_positive_signal'] = c1['time_s'] < a1['time_s'] and c2['time_s'] < a2['time_s']
            result['decision'] = 'INCONCLUSIVE' if result['b1_positive_signal'] else 'NO_GAIN'
            result['next_gate'] = 'Implement independent-row B8' if result['b1_positive_signal'] else 'STOP'
        else:
            result['b1_positive_signal'] = False
            result['decision'] = 'NO_GAIN'
            result['next_gate'] = 'STOP'
        result['status'] = 'completed'
        save()
        set_run_permissions(output)
        check(output)
    except BaseException as error:
        result.update(status='failed', decision='INCONCLUSIVE', error=repr(error), traceback=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', type=Path)
    parser.add_argument('--stage', choices=('b1', 'full', 'probe', 'recovery', 'compact-repeat', 'adaptive', 'graph-buckets', 'history-cache', 'parallel-probe', 'oracle-bound', 'draft-history', 'compute-wide', 'real-history', 'real-b2', 'real-backoff', 'embedding-probe', 'embedding-control-only'), default='b1',
                        help='oracle-bound intentionally uses references for diagnostics only, never submission scoring')
    parser.add_argument('--probe-trace', action='store_true', help='Capture one Eager and one Graph verification per B>1 load')
    parser.add_argument('--oracle-wide', action='store_true', help='Diagnostic K16/32/64 screen; no automatic repeats')
    parser.add_argument('--probe-wide', action='store_true', help='Load2/3 fixed-work K64 Eager/Graph probe')
    parser.add_argument('--prior-recovery-run', type=Path, help='Explicit prior recovery directory for compact-repeat')
    parser.add_argument('--prior-bucket-run', type=Path, help='Explicit prior Graph bucket directory for history-cache')
    parser.add_argument('--prior-embedding-run', type=Path, help='Explicit failed embedding-probe result directory')
    args = parser.parse_args()
    if args.oracle_wide and args.stage != 'oracle-bound':
        parser.error('--oracle-wide requires --stage oracle-bound')
    if args.probe_wide and args.stage != 'probe':
        parser.error('--probe-wide requires --stage probe')
    if args.stage == 'compact-repeat' and not args.check and args.prior_recovery_run is None:
        parser.error('compact-repeat requires --prior-recovery-run')
    if (args.stage == 'compact-repeat' and not args.check
            and not (args.prior_recovery_run / 'result.json').is_file()):
        parser.error('Prior recovery result.json does not exist at the explicit directory')
    if args.stage == 'history-cache' and not args.check and args.prior_bucket_run is None:
        parser.error('history-cache requires --prior-bucket-run')
    if (args.stage == 'history-cache' and not args.check
            and not (args.prior_bucket_run / 'result.json').is_file()):
        parser.error('Prior Graph bucket result.json does not exist at the explicit directory')
    if args.stage == 'embedding-control-only' and not args.check and (args.prior_embedding_run is None or not (args.prior_embedding_run / 'result.json').is_file()):
        parser.error('embedding-control-only requires --prior-embedding-run with result.json')
    if args.check:
        check(args.check)
    elif args.output:
        run(args.output.resolve(), stage=args.stage, probe_trace=args.probe_trace,
            prior_recovery_run=args.prior_recovery_run, prior_bucket_run=args.prior_bucket_run,
            oracle_wide=args.oracle_wide, probe_wide=args.probe_wide, prior_embedding_run=args.prior_embedding_run)
    else:
        parser.error('Specify --output or --check')
