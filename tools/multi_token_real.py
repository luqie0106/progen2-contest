"""Full legal adaptive-history generation screen; no Oracle proposals."""
import time


def check_real(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['real_loads']) == 2
    for load in result['real_loads']:
        assert load['exact'] and load['time_s'] > 0
        assert load['outputs'] == load['reference_outputs']
        assert load['final']['generated'] == [load['count']] * load['batch']
        assert load['final']['logical_kv_lengths'] == [load['length'] + load['count'] - 1] * load['batch']
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                limitation='Candidate full generation only; same-round current real control still required')


def real_screen(solution, cases, result, save, torch):
    result.update(real_loads=[], scope='Legal adaptive history complete generation, Load2/3',
                  decision='INCONCLUSIVE', timing='Synchronized complete generate; reset and preparation outside',
                  limitations=['No same-round latest real-combination control in this stage.',
                               'Mixed row K still shares rectangular width; compaction has real KV copy cost.'])
    solution.verification_padding = 64
    solution.experiment_mode = 'history-wide'
    solution.candidate_k = 64
    for load in cases:
        batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
        if batch == 1 or length != 32:
            continue
        solution.prepare_fallback(batch, length + count, all_buckets=True)
        solution.prepare_verification_graphs(batch, length + count, all_buckets=True,
                                             widths=(5, 9, 17, 33, 65))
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
        row = dict(id=load['id'], batch=batch, length=length, count=count, time_s=elapsed,
                   outputs=outputs, reference_outputs=load['reference_outputs'],
                   exact=outputs == load['reference_outputs'], iterations=iterations,
                   phases=solution.phase_times, final=solution._row_final,
                   verification_calls=len(iterations),
                   draft_s=sum(item['lookup_wall_s'] for item in iterations),
                   model_submit_and_wait_s=sum(item['model_enqueue_wall_s'] + item['download_sync_wall_s'] for item in iterations),
                   compaction_s=sum(item['compact_enqueue_wall_s'] for item in iterations))
        result['real_loads'].append(row)
        save()
        print('REAL_HISTORY', row['id'], 'full_s=', elapsed, 'exact=', row['exact'],
              'calls=', len(iterations), 'draft_s=', row['draft_s'], flush=True)
        if not row['exact']:
            raise ValueError('Full legal adaptive history Token gate failed')
