"""Full legal adaptive-history generation screen; no Oracle proposals."""
import gc
import time


def control_screen(cases, result, save, torch, root, device):
    """Measure the actual current submission before loading the candidate."""
    from submission.solution import Solution
    control = Solution(str(root / 'progen2/checkpoints/progen2-medium'),
                       str(root / 'progen2/tokenizer.json'), str(device))
    if not all(p.dtype == torch.float32 for p in control.model.parameters()):
        raise ValueError('Control parameters must be FP32')
    result['real_controls'] = []
    for load in cases:
        batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
        if batch not in (4, 8) or length != 32:
            continue
        control.reset()
        control.generate(load['warmup_prefixes'], count)
        control.reset()
        torch.cuda.synchronize(device)
        captures_before = control._capture_count
        start = time.perf_counter()
        outputs = control.generate(load['prefixes'], count)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        fc_out_enabled = getattr(control, '_fc_out_enabled', False)
        fc_out_bound = (fc_out_enabled and len(control._joined_parts) == len(control._fixed_fc_out) > 0 and all(
            parts['fc_out'] is fn for parts, fn in zip(control._joined_parts, control._fixed_fc_out))
        )
        row = dict(id=load['id'], time_s=elapsed, outputs=outputs,
                   exact=outputs == load['reference_outputs'],
                   captures_before=captures_before, captures_after=control._capture_count,
                   route=control.route_diagnostics(), fc_out_enabled=fc_out_enabled,
                   fc_out_bound=fc_out_bound)
        result['real_controls'].append(row)
        save()
        print('REAL_CONTROL', row['id'], 'full_s=', row['time_s'], 'exact=', row['exact'], flush=True)
        if not row['exact']:
            raise ValueError('Full control Token gate failed')
        if row['captures_before'] != row['captures_after'] or row['route']['route'] != 'single-graph':
            raise ValueError('Control captured a Graph in the timer or used the wrong route')
        if not row['fc_out_enabled'] or not row['fc_out_bound']:
            raise ValueError('Latest integration fc_out route not active')
    del control
    gc.collect()
    torch.cuda.empty_cache()


def check_real(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['real_loads']) == 2
    assert len(result['real_controls']) == 2
    controls = {row['id']: row for row in result['real_controls']}
    for load in result['real_loads']:
        control = controls[load['id']]
        assert control['exact'] and control['time_s'] > 0
        assert control['outputs'] == load['reference_outputs']
        assert control['captures_before'] == control['captures_after']
        assert control['route']['route'] == 'single-graph'
        assert load['exact'] and load['time_s'] > 0
        assert load['outputs'] == load['reference_outputs']
        assert load['final']['generated'] == [load['count']] * load['batch']
        assert load['final']['logical_kv_lengths'] == [load['length'] + load['count'] - 1] * load['batch']
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                limitation='One control followed by one candidate per load; screen only, no ABBA')


def check_jacobi(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['real_loads']) == len(result['real_controls']) == 2
    controls = {row['id']: row for row in result['real_controls']}
    for load in result['real_loads']:
        control = controls[load['id']]
        assert control['exact'] and control['route']['route'] == 'single-graph'
        assert control['captures_before'] == control['captures_after']
        assert 1 <= len(load['iterations']) <= 16 and load['time_s'] > 0
        assert load['exact'] and len(load['outputs']) == len(load['reference_outputs']) == load['batch']
        assert all(ref.startswith(out) for out, ref in zip(load['outputs'], load['reference_outputs']))
        assert [len(out) for out in load['outputs']] == load['final']['generated']
        assert load['final']['logical_kv_lengths'] == [load['length'] + n - 1 for n in load['final']['generated']]
        generated = [1] * load['batch']
        for iteration in load['iterations']:
            assert len(iteration['rows']) == load['batch']
            for index, row in enumerate(iteration['rows']):
                assert 0 <= row['accepted'] <= row['candidates'] <= 4
                assert row['advanced'] == (row['accepted'] + 1 if row['active'] else 0)
                generated[index] += row['advanced']
                assert row['generated'] == generated[index] <= load['count']
                assert row['logical_kv_length'] == load['length'] + generated[index] - 1
        assert generated == load['final']['generated']
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                limitation='16-round candidate prefix probe; no complete candidate timing or ABBA')


def real_screen(solution, cases, result, save, torch):
    jacobi = getattr(solution, 'jacobi_draft', False)
    result.update(real_loads=[], scope=('Full-model previous-prediction Draft, at most 16 rounds, Load2/3'
                                       if jacobi else 'Legal adaptive history complete generation, Load2/3'),
                  decision='INCONCLUSIVE', timing=('Synchronized partial generate; reset and preparation outside'
                                                    if jacobi else 'Synchronized complete generate; reset and preparation outside'),
                  limitations=['One control followed by one candidate per load; order effects are possible.',
                               'Mixed row K still shares rectangular width; compaction has real KV copy cost.'])
    solution.verification_padding = 64
    solution.experiment_mode = 'history-wide'
    solution.candidate_k = 4 if jacobi else 64
    for load in cases:
        batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
        if batch == 1 or length != 32:
            continue
        solution.prepare_fallback(batch, length + count, all_buckets=True)
        solution.prepare_verification_graphs(batch, length + count, all_buckets=True,
                                             widths=(5,) if jacobi else (5, 9, 17, 33, 65))
        # Warmup uses different public warmup prompts, with fresh request-local tables.
        solution.reset()
        solution.generate(load['warmup_prefixes'], count)
        solution.reset()
        torch.cuda.synchronize(solution.device)
        start = time.perf_counter()
        outputs = solution.generate(load['prefixes'], count)
        torch.cuda.synchronize(solution.device)
        elapsed = time.perf_counter() - start
        iterations = solution.iterations
        active_rows = [item for iteration in iterations for item in iteration['rows'] if item['active']]
        verification = [item for item in iterations if item['route'] == 'verification_graph']
        control = next(item for item in result['real_controls'] if item['id'] == load['id'])
        row = dict(id=load['id'], batch=batch, length=length, count=count, time_s=elapsed,
                   control_time_s=control['time_s'],
                   outputs=outputs, reference_outputs=load['reference_outputs'],
                   exact=(all(ref.startswith(out) for out, ref in zip(outputs, load['reference_outputs']))
                          if jacobi else outputs == load['reference_outputs']), iterations=iterations,
                   phases=solution.phase_times, final=solution._row_final,
                   verification_calls=len(verification),
                   verification_submit_and_wait_s=sum(item['model_enqueue_wall_s'] + item['download_sync_wall_s'] for item in verification),
                   accepted_candidates=sum(item['accepted'] for item in active_rows),
                   proposed_candidates=sum(item['candidates'] for item in active_rows),
                   active_row_rounds=len(active_rows),
                   draft_s=sum(item['lookup_wall_s'] for item in iterations),
                   model_submit_and_wait_s=sum(item['model_enqueue_wall_s'] + item['download_sync_wall_s'] for item in iterations),
                   compaction_s=sum(item['compact_enqueue_wall_s'] for item in iterations))
        result['real_loads'].append(row)
        if not jacobi:
            row['reduction_pct'] = 100 * (1 - elapsed / control['time_s'])
        save()
        print('JACOBI_PROBE' if jacobi else 'REAL_HISTORY', row['id'], 'elapsed_s=', elapsed, 'exact=', row['exact'],
              'control_full_s=', control['time_s'], 'reduction_pct=', row.get('reduction_pct'),
              'calls=', len(iterations), 'draft_s=', row['draft_s'], flush=True)
        if not row['exact']:
            raise ValueError('Full legal adaptive history Token gate failed')
