"""Same-round Load3 history fallback comparison against the real submission."""

from tools.multi_token_real import real_screen


def b2_screen(solution, cases, result, save, torch):
    selected = [case for case in cases if case['batch_size'] == 4
                and case['prefix_tokens'] == 32 and case['new_tokens'] == 512]
    if len(selected) != 1:
        raise ValueError('Expected the single Load3 case')
    result['b2_variants'] = []
    result['scope'] = 'Load3 real control, history B2 versus padded B4 fallback'
    result['decision'] = 'INCONCLUSIVE'
    result['limitations'] = ['One fixed-order sample per path; not ABBA.',
                             'Verification submit/wait is host wall time, not device time.']
    for padded in (False, True):
        solution.pad_two_fallback = padded
        record = dict(padded_b2=padded, real_controls=result['real_controls'])
        result['b2_variants'].append(record)
        save()
        real_screen(solution, selected, record, save, torch)
        load = record['real_loads'][0]
        print('B2_FALLBACK', 'padded=', padded, 'full_s=', load['time_s'],
              'exact=', load['exact'], flush=True)


def check_b2(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['real_controls']) == 1
    control = result['real_controls'][0]
    assert control['exact'] and control['time_s'] > 0
    assert control['captures_before'] == control['captures_after']
    assert control['route']['route'] == 'single-graph'
    variants = result['b2_variants']
    assert [v['padded_b2'] for v in variants] == [False, True]
    for variant in variants:
        assert len(variant['real_loads']) == 1
        row = variant['real_loads'][0]
        assert row['id'] == control['id'] and row['outputs'] == control['outputs']
        assert row['outputs'] == row['reference_outputs'] and row['exact'] and row['time_s'] > 0
        assert row['final']['generated'] == [512] * 4
        assert row['final']['logical_kv_lengths'] == [543] * 4
        progress = [0] * 4
        for iteration in row['iterations']:
            for index, item in enumerate(iteration['rows']):
                assert 0 <= item['accepted'] <= item['candidates'] <= 64
                assert item['advanced'] == item['accepted'] + int(item['active'])
                progress[index] += item['advanced']
                assert item['logical_kv_length'] == 32 + progress[index]
        assert progress == [511] * 4
        routes = [i['route'] for i in row['iterations']]
        assert ('single_graph_padded_b4' in routes) == variant['padded_b2']
    original, padded = (v['real_loads'][0]['time_s'] for v in variants)
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                control_s=control['time_s'], original_history_s=original, padded_history_s=padded,
                padded_reduction_pct=100 * (1 - padded / original),
                limitation='Single fixed-order samples; full four-load comparison pending')
