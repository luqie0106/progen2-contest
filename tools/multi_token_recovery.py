"""Separate full-generation screens for all-miss Graph and active-row packing."""
import json
import time

from tools.multi_token_full import check_metrics, summarize, row_position_check


def check_compact_preparation(batch, shapes, hidden_width):
    expected = {(bucket, width) for bucket in (1, 2, 4, 8) if bucket <= batch for width in range(1, 18)}
    assert {(shape['batch'], shape['width']) for shape in shapes} == expected
    assert all(shape['gelu_elements'] == shape['batch'] * shape['width'] * 4 * hidden_width for shape in shapes)


def check_recovery(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['recovery_loads']) == 2
    variants = result.get('recovery_variants', ['integration', 'control', 'fallback', 'compact'])
    for load in result['recovery_loads']:
        if result.get('compact_prewarm_version') == 1:
            check_compact_preparation(load['batch'], load['prepared_compact_shapes'], load['hidden_width'])
        assert load['position_check']['exact'] and load['position_check']['single_graph_exact']
        assert load['position_check']['single_graph'] is not None
        assert len(load['warmups']) == len(variants) and all(row['exact'] for row in load['warmups'])
        assert [row['variant'] for row in load['runs']] == variants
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
                prepared = {(shape['batch'], shape['width']) for shape in load.get('prepared_compact_shapes', [])}
                for item in iterations:
                    assert item['bucket'] in (1, 2, 4, 8) and item['bucket'] <= previous
                    assert item['route'] == 'eager'
                    assert bool(item['compact_payload_bytes']) == (item['bucket'] < previous)
                    if result.get('compact_prewarm_version') == 1:
                        assert (item['bucket'], item['matrix_rows'] // item['bucket']) in prepared
                    previous = item['bucket']
    return dict(offline_check='PASS', scope='Two independent recovery screens. Same K=16 and candidates.',
                loads=[dict(load=row['id'], comparisons=row['comparisons']) for row in result['recovery_loads']])


def recovery_screen(solution, cases, result, save, torch, contest, prior_recovery_run=None):
    from multi_token_verification.solution import Control

    result.update(scope='Load2/3 separate full-generation recovery screens', recovery_loads=[],
                  decision='INCONCLUSIVE',
                  recovery_policy='One full screen each, independent variants. No automatic combination or promotion. '
                                  'Report both prototype-relative and integration-relative reduction.',
                  target='Each load at least 60% complete-generation reduction vs integration')
    compact_only = result['stage'] == 'compact-repeat'
    variants = ['integration', 'control', 'compact'] if compact_only else ['integration', 'control', 'fallback', 'compact']
    result['recovery_variants'] = variants
    result['compact_prewarm_version'] = 1
    prior = None
    if compact_only:
        prior = json.loads((prior_recovery_run / 'result.json').read_text())
        check_recovery(prior)
        for key in ('integration_base', 'torch', 'hip', 'arch'):
            if prior['identity'][key] != result['identity'][key]:
                raise ValueError('Prior evidence environment differs: ' + key)
        for name, digest in result['identity']['computation_sha256'].items():
            if name != 'multi_token_verification/recovery.py' and prior['identity']['computation_sha256'].get(name) != digest:
                raise ValueError('Prior unchanged computation source differs: ' + name)
        result['reused_recovery_evidence'] = dict(directory=str(prior_recovery_run),
                                                commit=prior['identity']['commit'],
                                                scope='Mixed-position Graph and prior fallback evidence. Compact timing rerun.')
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
                   reference=load['reference_outputs'], warmups=[], runs=[])
        result['recovery_loads'].append(row)
        save()
        row['prepared_compact_shapes'] = solution.prepare_compact(batch, length + count)
        save()
        if compact_only:
            row['position_check'] = next(item['position_check'] for item in prior['recovery_loads'] if item['id'] == load['id'])
            row['position_check_source'] = 'reused from explicit prior recovery evidence'
        else:
            solution.prepare_fallback(batch, length + count)
            row['position_check'] = row_position_check(solution, load, torch, solution.fallback_predictions)
            row['position_check_source'] = 'current execution'
        save()
        if not row['position_check']['exact']:
            raise ValueError('Mixed-position single Graph Token gate failed')

        # Each warmup is a full call. C variants run consecutively without
        # caller reset and must match this same request's true integration run.
        expected = None
        for variant in variants:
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
        for variant in variants:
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
