"""Isolate fixed-width verification Graphs on the accepted adaptive control."""
import time

from multi_token_verification.adaptive import AdaptiveK, graph_width
from tools.multi_token_full import check_metrics, summarize, row_position_check
from tools.multi_token_recovery import check_compact_preparation


def check_buckets(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['bucket_loads']) == 2
    for load in result['bucket_loads']:
        check_compact_preparation(load['batch'], load['prepared_shapes'], load['hidden_width'])
        assert load['position_check']['exact'] and load['position_check']['graph_parallel_exact']
        assert len(load['wide_graph_checks']) == 3 * (4 if load['batch'] == 8 else 3)
        for check in load['wide_graph_checks']:
            assert check['exact'] and check['graph'] == check['eager']
        assert len(load['warmups']) == 3 and all(row['exact'] for row in load['warmups'])
        assert [row['variant'] for row in load['runs']] == ['integration', 'adaptive', 'adaptive-graph']
        control = None
        for run in load['runs']:
            assert run['exact'] and run['time_s'] > 0 and run['outputs'] == load['reference']
            if run['variant'] == 'integration':
                continue
            check_metrics(run['metrics'], load['batch'], load['length'], load['count'], 16)
            iterations = run['metrics']['iterations']
            if run['variant'] == 'adaptive':
                control = [(item['rows'], item['candidate_limits']) for item in iterations]
            else:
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
                elif run['variant'] == 'adaptive-graph':
                    assert item['route'] == 'verification_graph'
                    assert item['matrix_rows'] == item['bucket'] * graph_width(unpadded)
                else:
                    assert item['route'] == 'eager' and item['matrix_rows'] == item['unpadded_matrix_rows']
    return dict(offline_check='PASS', scope='Same adaptive policy and per-row advancement, fixed Graph buckets only.',
                loads=[dict(load=load['id'], comparison=load['comparison']) for load in result['bucket_loads']])


def bucket_screen(solution, cases, result, save, torch, contest):
    from multi_token_verification.solution import Control

    result.update(bucket_loads=[], decision='INCONCLUSIVE', scope='Load2/3 fixed verification Graph bucket screen',
                  bucket_policy='Active batch 1/2/4/8, verification input width 1/5/9/17. '
                                'Same request-local adaptive K. Real sizes mask padded queries/keys.',
                  promotion='One independent full screen. Compare adaptive-graph with adaptive and integration.')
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

        row['position_check'] = row_position_check(solution, load, torch, batch_verifier=validate_wide_graphs)
        save()
        if not row['position_check']['exact']:
            raise ValueError('Mixed-position wide Graph/sequential Token gate failed')
        expected = None
        for variant in ('integration', 'adaptive', 'adaptive-graph'):
            outputs = generate(variant, load['warmup_prefixes'], count)
            torch.cuda.synchronize(solution.device)
            outputs = contest.validate_outputs(outputs, batch, count)
            if expected is None:
                expected = outputs
            row['warmups'].append(dict(variant=variant, exact=outputs == expected))
            save()
            if outputs != expected:
                raise ValueError('Bucket warmup request-independence Token gate failed')
        for variant in ('integration', 'adaptive', 'adaptive-graph'):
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
                                 incremental_reduction_percent=100 * (1 - candidate / control),
                                 integration_reduction_percent=100 * (1 - candidate / baseline),
                                 target_60_percent_met=candidate <= .4 * baseline)
        save()
    result['decision'] = ('INCONCLUSIVE' if any(load['comparison']['integration_reduction_percent'] > 0
                          for load in result['bucket_loads']) else 'NO_GAIN')
