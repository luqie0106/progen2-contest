"""Separate full-generation screens for all-miss Graph and active-row packing."""
import time

from tools.multi_token_full import check_metrics, summarize, row_position_check


def check_recovery(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['recovery_loads']) == 2
    for load in result['recovery_loads']:
        assert load['position_check']['exact'] and load['position_check']['single_graph_exact']
        assert load['position_check']['single_graph'] is not None
        assert len(load['warmups']) == 4 and all(row['exact'] for row in load['warmups'])
        assert [row['variant'] for row in load['runs']] == ['integration', 'control', 'fallback', 'compact']
        control = load['runs'][1]['metrics']['iterations']
        for run in load['runs']:
            assert run['exact'] and run['time_s'] > 0 and run['outputs'] == load['reference']
            if run['variant'] == 'integration':
                continue
            check_metrics(run['metrics'], load['batch'], load['length'], load['count'], 16)
            iterations = run['metrics']['iterations']
            assert len(iterations) == len(control)
            assert [row['rows'] for row in iterations] == [row['rows'] for row in control]
            if run['variant'] == 'fallback':
                for item in iterations:
                    expected = not any(row['candidates'] for row in item['rows'] if row['active'])
                    assert (item['route'] == 'single_graph') == expected
                    assert item['bucket'] == load['batch'] and item['compact_payload_bytes'] == 0
            if run['variant'] == 'compact':
                previous = load['batch']
                for item in iterations:
                    assert item['bucket'] in (1, 2, 4, 8) and item['bucket'] <= previous
                    assert item['route'] == 'eager'
                    assert bool(item['compact_payload_bytes']) == (item['bucket'] < previous)
                    previous = item['bucket']
    return dict(offline_check='PASS', scope='Two independent recovery screens. Same K=16 and candidates.',
                loads=[dict(load=row['id'], comparisons=row['comparisons']) for row in result['recovery_loads']])


def recovery_screen(solution, cases, result, save, torch, contest):
    from multi_token_verification.solution import Control

    result.update(scope='Load2/3 separate full-generation recovery screens', recovery_loads=[],
                  decision='INCONCLUSIVE',
                  recovery_policy='One full screen each, independent variants. No automatic combination or promotion. '
                                  'Report both prototype-relative and integration-relative reduction.',
                  target='Each load at least 60% complete-generation reduction vs integration')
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
        row = dict(id=load['id'], batch=batch, length=length, count=count,
                   reference=load['reference_outputs'], warmups=[], runs=[])
        result['recovery_loads'].append(row)
        save()
        solution.prepare_rows(batch, length + count)
        solution.prepare_fallback(batch, length + count)
        row['position_check'] = row_position_check(solution, load, torch, solution.fallback_predictions)
        save()
        if not row['position_check']['exact']:
            raise ValueError('Mixed-position single Graph Token gate failed')

        # Each warmup is a full call. C variants run consecutively without
        # caller reset and must match this same request's true integration run.
        expected = None
        for variant in ('integration', 'control', 'fallback', 'compact'):
            outputs = generate(variant, load['warmup_prefixes'], count)
            torch.cuda.synchronize(solution.device)
            outputs = contest.validate_outputs(outputs, batch, count)
            if expected is None:
                expected = outputs
            warmup = dict(variant=variant, exact=outputs == expected, outputs=outputs)
            row['warmups'].append(warmup)
            save()
            if not warmup['exact']:
                raise ValueError('Warmup/request-state Token gate failed')
        for variant in ('integration', 'control', 'fallback', 'compact'):
            solution.reset()
            torch.cuda.synchronize(solution.device)
            started = time.perf_counter()
            outputs = generate(variant, load['prefixes'], count)
            torch.cuda.synchronize(solution.device)
            elapsed = time.perf_counter() - started
            outputs = contest.validate_outputs(outputs, batch, count)
            sample = dict(variant=variant, time_s=elapsed, outputs=outputs,
                          exact=outputs == load['reference_outputs'])
            if variant != 'integration':
                sample['metrics'] = solution.take_metrics()
                check_metrics(sample['metrics'], batch, length, count, 16)
                sample['summary'] = summarize(sample['metrics'], batch, count)
                iterations = sample['metrics']['iterations']
                sample['single_graph_calls'] = sum(item.get('route') == 'single_graph' for item in iterations)
                sample['compactions'] = sum(bool(item.get('compact_payload_bytes')) for item in iterations)
                sample['compact_payload_bytes'] = sum(item.get('compact_payload_bytes', 0) for item in iterations)
                sample['compact_enqueue_wall_s'] = sum(item.get('compact_enqueue_wall_s', 0) for item in iterations)
                sample['buckets'] = sorted({item.get('bucket', batch) for item in iterations}, reverse=True)
            row['runs'].append(sample)
            save()
            print(f'RECOVERY {load["id"]} {variant} {elapsed:.6f}s exact={sample["exact"]}', flush=True)
            if not sample['exact']:
                raise ValueError('Full-generation recovery Token gate failed')
        integration_s, control_s = (run['time_s'] for run in row['runs'][:2])
        row['comparisons'] = [dict(variant=run['variant'], time_s=run['time_s'],
            prototype_reduction_percent=100 * (1 - run['time_s'] / control_s),
            integration_reduction_percent=100 * (1 - run['time_s'] / integration_s),
            target_60_percent_met=run['time_s'] <= .4 * integration_s,
            recovery_signal=run['time_s'] <= .98 * control_s)
            for run in row['runs'][2:]]
        save()
    result['decision'] = ('INCONCLUSIVE' if any(comparison['integration_reduction_percent'] > 0
                          for load in result['recovery_loads'] for comparison in load['comparisons']) else 'NO_GAIN')
