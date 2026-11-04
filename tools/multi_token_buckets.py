"""Isolate fixed-width verification Graphs on the accepted adaptive control."""
import json
from pathlib import Path
import time

from multi_token_verification.adaptive import AdaptiveK, graph_width
from tools.multi_token_full import check_metrics, summarize, row_position_check
from tools.multi_token_recovery import check_compact_preparation


def check_buckets(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['bucket_loads']) == 2
    history_mode = result.get('stage') == 'history-cache'
    for load in result['bucket_loads']:
        check_compact_preparation(load['batch'], load['prepared_shapes'], load['hidden_width'])
        assert load['position_check']['exact'] and load['position_check']['graph_parallel_exact']
        assert len(load['wide_graph_checks']) == 3 * (4 if load['batch'] == 8 else 3)
        for check in load['wide_graph_checks']:
            assert check['exact'] and check['graph'] == check['eager']
        assert len(load['warmups']) == 3 and all(row['exact'] for row in load['warmups'])
        variants = ['integration', 'adaptive-graph', 'history-graph'] if history_mode else ['integration', 'adaptive', 'adaptive-graph']
        assert [row['variant'] for row in load['runs']] == variants
        control = None
        for run in load['runs']:
            assert run['exact'] and run['time_s'] > 0 and run['outputs'] == load['reference']
            if run['variant'] == 'integration':
                continue
            check_metrics(run['metrics'], load['batch'], load['length'], load['count'], 16)
            iterations = run['metrics']['iterations']
            if run['variant'] == variants[1]:
                control = [(item['rows'], item['candidate_limits']) for item in iterations]
            elif not history_mode:
                assert [(item['rows'], item['candidate_limits']) for item in iterations] == control
            policy = AdaptiveK(load['batch'])
            previous = load['batch']
            for item in iterations:
                assert item['candidate_limits'] == policy.limits()
                assert all(row['candidates'] <= limit for row, limit in zip(item['rows'], item['candidate_limits']))
                policy.observe(item['rows'])
                assert item['bucket'] in (1, 2, 4, 8) and item['bucket'] <= previous
                previous = item['bucket']
                unpadded = item['unpadded_matrix_rows'] // item['bucket']
                no_candidates = not any(row['candidates'] for row in item['rows'])
                if no_candidates:
                    assert item['route'] == 'single_graph' and item['matrix_rows'] == item['bucket']
                elif history_mode or run['variant'] == 'adaptive-graph':
                    assert item['route'] == 'verification_graph'
                    assert item['matrix_rows'] == item['bucket'] * graph_width(unpadded)
                else:
                    assert item['route'] == 'eager' and item['matrix_rows'] == item['unpadded_matrix_rows']
    return dict(offline_check='PASS', scope=('Request-local history candidate screen.' if history_mode else
                                            'Same adaptive policy and per-row advancement, fixed Graph buckets only.'),
                loads=[dict(load=load['id'], comparison=load['comparison']) for load in result['bucket_loads']])


def bucket_screen(solution, cases, result, save, torch, contest, prior_bucket_run=None):
    from multi_token_verification.solution import Control

    result.update(bucket_loads=[], decision='INCONCLUSIVE', scope='Load2/3 fixed verification Graph bucket screen',
                  bucket_policy='Active batch 1/2/4/8, verification input width 1/5/9/17. '
                                'Same request-local adaptive K. Real sizes mask padded queries/keys.',
                  promotion='One independent full screen. Compare adaptive-graph with adaptive and integration.')
    history_mode = result['stage'] == 'history-cache'
    variants = ['integration', 'adaptive-graph', 'history-graph'] if history_mode else ['integration', 'adaptive', 'adaptive-graph']
    prior = None
    if history_mode:
        prior = json.loads((prior_bucket_run / 'result.json').read_text())
        check_buckets(prior)
        if prior['stage'] != 'graph-buckets':
            raise ValueError('History screen requires explicit prior graph-buckets evidence')
        for key in ('integration_base', 'torch', 'hip', 'arch'):
            if prior['identity'][key] != result['identity'][key]:
                raise ValueError('Prior Graph environment differs: ' + key)
        libraries = []
        for identity in (prior['identity'], result['identity']):
            libraries.append({Path(item['path']).name: item['sha256'] for item in identity['loaded_libraries']
                              if Path(item['path']).name.startswith(('librocblas', 'libhipblas'))})
        if libraries[0] != libraries[1]:
            raise ValueError('Prior Graph BLAS library identity differs')
        for name, digest in result['identity']['computation_sha256'].items():
            if name not in ('multi_token_verification/recovery.py', 'multi_token_verification/history.py'):
                if prior['identity']['computation_sha256'].get(name) != digest:
                    raise ValueError('Unchanged Graph computation source differs: ' + name)
        result.update(scope='Load2/3 request-local n-gram transition candidate screen',
            candidate_policy='Contexts 0..8. Longest observed suffix, most frequent next token, '
                             'recency tie break. Draft continuations never update counts. '
                             'Observed tokens restricted to current request. Same adaptive K controller.',
            reused_graph_evidence=dict(directory=str(prior_bucket_run), commit=prior['identity']['commit']),
            promotion='One full candidate-source screen. Compare model calls, progression, cost and complete time.')
    solution.candidate_k = 16

    def generate(variant, prefixes, count):
        if variant == 'integration':
            return Control.generate(solution, prefixes, count)
        solution.experiment_mode = variant
        return solution.generate(prefixes, count)

    for load in cases:
        if load['prefix_tokens'] != 32 or load['batch_size'] == 1:
            continue
        batch, length, count = (load[key] for key in ('batch_size', 'prefix_tokens', 'new_tokens'))
        row = dict(id=load['id'], batch=batch, length=length, count=count, hidden_width=solution.width,
                   reference=load['reference_outputs'], wide_graph_checks=[], warmups=[], runs=[])
        result['bucket_loads'].append(row)
        save()
        row['prepared_shapes'] = solution.prepare_compact(batch, length + count)
        solution.prepare_fallback(batch, length + count, all_buckets=True)
        solution.prepare_verification_graphs(batch, length + count)

        def validate_wide_graphs(inputs, positions, sizes):
            last = None
            for bucket in (1, 2, 4, 8):
                if bucket > batch:
                    continue
                for width in (3, 7, 17):
                    current = inputs[:bucket, :width]
                    current_sizes = sizes[:bucket].clamp_max(width)
                    actual, padded = solution.verification_predictions(current, positions[:bucket], current_sizes)
                    actual = actual.cpu().tolist()
                    expected = solution._verify_rows(current, positions[:bucket], current_sizes).cpu().tolist()
                    valid_sizes = current_sizes.cpu().tolist()
                    graph_values = [values[:size] for values, size in zip(actual, valid_sizes)]
                    eager_values = [values[:size] for values, size in zip(expected, valid_sizes)]
                    check = dict(batch=bucket, width=width, padded_width=padded, sizes=valid_sizes,
                                 graph=graph_values, eager=eager_values, exact=graph_values == eager_values)
                    row['wide_graph_checks'].append(check)
                    save()
                    if not check['exact']:
                        raise ValueError('Padded verification Graph exact prediction gate failed')
                    last = actual
            return torch.tensor(last, dtype=torch.long, device=solution.device)

        if history_mode:
            old = next(item for item in prior['bucket_loads'] if item['id'] == load['id'])
            row['position_check'] = old['position_check']
            row['wide_graph_checks'] = old['wide_graph_checks']
            row['position_check_source'] = 'reused from explicit prior Graph bucket evidence'
        else:
            row['position_check'] = row_position_check(solution, load, torch, batch_verifier=validate_wide_graphs)
            row['position_check_source'] = 'current execution'
        save()
        if not row['position_check']['exact']:
            raise ValueError('Mixed-position wide Graph/sequential Token gate failed')
        expected = None
        for variant in variants:
            outputs = generate(variant, load['warmup_prefixes'], count)
            torch.cuda.synchronize(solution.device)
            outputs = contest.validate_outputs(outputs, batch, count)
            if expected is None:
                expected = outputs
            row['warmups'].append(dict(variant=variant, exact=outputs == expected))
            save()
            if outputs != expected:
                raise ValueError('Bucket warmup request-independence Token gate failed')
        for variant in variants:
            solution.reset()
            torch.cuda.synchronize(solution.device)
            started = time.perf_counter()
            outputs = generate(variant, load['prefixes'], count)
            torch.cuda.synchronize(solution.device)
            elapsed = time.perf_counter() - started
            outputs = contest.validate_outputs(outputs, batch, count)
            sample = dict(variant=variant, time_s=elapsed, outputs=outputs, exact=outputs == load['reference_outputs'])
            if variant != 'integration':
                sample['metrics'] = solution.take_metrics()
                check_metrics(sample['metrics'], batch, length, count, 16)
                sample['summary'] = summarize(sample['metrics'], batch, count)
                iterations = sample['metrics']['iterations']
                sample['routes'] = {route: sum(item['route'] == route for item in iterations)
                                    for route in ('eager', 'single_graph', 'verification_graph')}
                sample['matrix_input_positions'] = sum(item['matrix_rows'] for item in iterations)
                sample['extra_graph_padding_positions'] = sum(
                    item['matrix_rows'] - item['unpadded_matrix_rows'] for item in iterations)
            row['runs'].append(sample)
            save()
            print(f'BUCKETS {load["id"]} {variant} {elapsed:.6f}s exact={sample["exact"]}', flush=True)
            if not sample['exact']:
                raise ValueError('Full-generation Graph bucket Token gate failed')
        baseline, control, candidate = (run['time_s'] for run in row['runs'])
        row['comparison'] = dict(integration_s=baseline, adaptive_s=control, graph_s=candidate,
                                 control_variant=variants[1], candidate_variant=variants[2],
                                 incremental_reduction_percent=100 * (1 - candidate / control),
                                 integration_reduction_percent=100 * (1 - candidate / baseline),
                                 target_60_percent_met=candidate <= .4 * baseline)
        save()
    result['decision'] = ('INCONCLUSIVE' if any(load['comparison']['integration_reduction_percent'] > 0
                          for load in result['bucket_loads']) else 'NO_GAIN')
