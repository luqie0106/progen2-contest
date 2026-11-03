"""Small staged screen for compact Graph fallback and acceptance-driven K."""
import time

from multi_token_verification.adaptive import AdaptiveK
from tools.multi_token_full import check_metrics, summarize, row_position_check
from tools.multi_token_recovery import check_compact_preparation


def check_adaptive(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['adaptive_loads']) == 2
    variants = ['integration', 'compact', 'compact-fallback', 'adaptive']
    for load in result['adaptive_loads']:
        check_compact_preparation(load['batch'], load['prepared_shapes'], load['hidden_width'])
        assert load['position_check']['exact']
        assert len(load['bucket_graph_checks']) == (4 if load['batch'] == 8 else 3)
        reference = [[row[0]] for row in load['position_check']['sequential']]
        for check in load['bucket_graph_checks']:
            assert check['exact'] and check['graph'] == reference[:check['bucket']]
        assert len(load['warmups']) == 4 and all(row['exact'] for row in load['warmups'])
        assert [run['variant'] for run in load['runs']] == variants
        compact_rows = None
        for run in load['runs']:
            assert run['exact'] and run['outputs'] == load['reference'] and run['time_s'] > 0
            if run['variant'] == 'integration':
                continue
            check_metrics(run['metrics'], load['batch'], load['length'], load['count'], 16)
            iterations = run['metrics']['iterations']
            prepared = {(shape['batch'], shape['width']) for shape in load['prepared_shapes']}
            previous_bucket = load['batch']
            for item in iterations:
                assert item['bucket'] in (1, 2, 4, 8) and item['bucket'] <= previous_bucket
                assert (item['bucket'], item['matrix_rows'] // item['bucket']) in prepared
                previous_bucket = item['bucket']
            if run['variant'] == 'compact':
                compact_rows = [item['rows'] for item in iterations]
                assert all(item['route'] == 'eager' for item in iterations)
            else:
                for item in iterations:
                    assert (item['route'] == 'single_graph') == (not any(row['candidates'] for row in item['rows']))
            if run['variant'] == 'compact-fallback':
                assert [item['rows'] for item in iterations] == compact_rows
            if run['variant'] == 'adaptive':
                policy = AdaptiveK(load['batch'])
                for item in iterations:
                    assert item['candidate_limits'] == policy.limits()
                    assert all(row['candidates'] <= limit for row, limit in zip(item['rows'], item['candidate_limits']))
                    policy.observe(item['rows'])
    return dict(offline_check='PASS', scope='Complete generation. Per-round cost and advancement both recorded.',
                loads=[dict(load=row['id'], comparisons=row['comparisons']) for row in result['adaptive_loads']])


def adaptive_screen(solution, cases, result, save, torch, contest):
    from multi_token_verification.solution import Control

    result.update(adaptive_loads=[], scope='Load2/3 incremental compact/fallback/adaptive screen', decision='INCONCLUSIVE',
                  adaptive_policy='Start K16. Any nonempty zero-match proposal triggers four K0 iterations, '
                                  'then K4. Full match doubles cap up to16. Partial match sets K4/8/16 '
                                  'for accepted lengths <4/<8/>=8. Request-local, no per-load tuning.',
                  promotion='Single quick screen. Each incremental change compared with its immediate control. '
                            'Also compare complete time with integration and the 60% target.')
    solution.candidate_k = 16
    variants = ['integration', 'compact', 'compact-fallback', 'adaptive']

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
                   reference=load['reference_outputs'], bucket_graph_checks=[], warmups=[], runs=[])
        result['adaptive_loads'].append(row)
        save()
        row['prepared_shapes'] = solution.prepare_compact(batch, length + count)
        solution.prepare_fallback(batch, length + count, all_buckets=True)

        def validate_bucket_graphs(inputs, positions):
            last = None
            for bucket in (1, 2, 4, 8):
                if bucket > batch:
                    continue
                actual = solution.fallback_predictions(inputs[:bucket], positions[:bucket]).cpu().tolist()
                sizes = torch.ones(bucket, dtype=torch.long, device=solution.device)
                expected = solution._verify_rows(inputs[:bucket], positions[:bucket], sizes,
                                                single_native=bucket in (1, 4, 8)).cpu().tolist()
                check = dict(bucket=bucket, graph=actual, eager=expected, exact=actual == expected)
                row['bucket_graph_checks'].append(check)
                save()
                if not check['exact']:
                    raise ValueError('Bucket Graph/Eager exact prediction gate failed')
                last = actual
            return torch.tensor(last, dtype=torch.long, device=solution.device)

        row['position_check'] = row_position_check(solution, load, torch, validate_bucket_graphs)
        save()
        reference = [[predictions[0]] for predictions in row['position_check']['sequential']]
        if not row['position_check']['exact'] or any(
                check['graph'] != reference[:check['bucket']] for check in row['bucket_graph_checks']):
            raise ValueError('Mixed-position bucket Graph/sequential Token gate failed')
        warm_reference = None
        for variant in variants:
            outputs = generate(variant, load['warmup_prefixes'], count)
            torch.cuda.synchronize(solution.device)
            outputs = contest.validate_outputs(outputs, batch, count)
            if warm_reference is None:
                warm_reference = outputs
            row['warmups'].append(dict(variant=variant, exact=outputs == warm_reference))
            save()
            if outputs != warm_reference:
                raise ValueError('Warmup request-independence Token gate failed')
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
                sample['single_graph_calls'] = sum(item['route'] == 'single_graph' for item in iterations)
                sample['matrix_input_positions'] = sum(item['matrix_rows'] for item in iterations)
                sample['zero_cap_active_row_iterations'] = sum(
                    sum(state['active'] and limit == 0 for state, limit in zip(item['rows'], item['candidate_limits']))
                    for item in iterations if item['candidate_limits'] is not None)
            row['runs'].append(sample)
            save()
            print(f'ADAPTIVE {load["id"]} {variant} {elapsed:.6f}s exact={sample["exact"]}', flush=True)
            if not sample['exact']:
                raise ValueError('Full-generation adaptive Token gate failed')
        baseline_s = row['runs'][0]['time_s']
        row['comparisons'] = [dict(variant=current['variant'], time_s=current['time_s'],
            control_variant=previous['variant'], incremental_reduction_percent=100 * (1 - current['time_s'] / previous['time_s']),
            integration_reduction_percent=100 * (1 - current['time_s'] / baseline_s),
            target_60_percent_met=current['time_s'] <= .4 * baseline_s)
            for previous, current in zip(row['runs'][1:], row['runs'][2:])]
        save()
    result['decision'] = ('INCONCLUSIVE' if any(comparison['integration_reduction_percent'] > 0
                          for load in result['adaptive_loads'] for comparison in load['comparisons']) else 'NO_GAIN')
