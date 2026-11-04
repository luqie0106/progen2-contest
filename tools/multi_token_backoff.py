"""Full Load2/3 screen of request-local progressive cooldown."""
from tools.multi_token_real import real_screen


def backoff_screen(solution, cases, result, save, torch):
    result.update(backoff_variants=[], decision='INCONCLUSIVE',
                  scope='Load2/3 real control, fixed versus progressive cooldown',
                  limitations=['One fixed-order sample per path; not ABBA.',
                               'Verification submit/wait is host wall time, not device time.'])
    solution.pad_two_fallback = False
    for enabled in (False, True):
        solution.history_backoff = enabled
        record = dict(backoff=enabled, real_controls=result['real_controls'])
        result['backoff_variants'].append(record)
        save()
        real_screen(solution, cases, record, save, torch)


def check_backoff(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    controls = {row['id']: row for row in result['real_controls']}
    assert len(controls) == 2
    for row in controls.values():
        assert row['exact'] and row['time_s'] > 0
        assert row['captures_before'] == row['captures_after'] and row['route']['route'] == 'single-graph'
        assert row['fc_out_enabled'] and row['fc_out_bound']
    variants = result['backoff_variants']
    assert [v['backoff'] for v in variants] == [False, True]
    times = []
    for variant in variants:
        rows = variant['real_loads']
        assert len(rows) == 2 and {row['id'] for row in rows} == set(controls)
        for row in rows:
            assert row['exact'] and row['time_s'] > 0
            assert row['outputs'] == row['reference_outputs'] == controls[row['id']]['outputs']
            assert row['final']['generated'] == [row['count']] * row['batch']
            assert row['final']['logical_kv_lengths'] == [row['length'] + row['count'] - 1] * row['batch']
            progress = [0] * row['batch']
            for iteration in row['iterations']:
                assert iteration['route'] != 'single_graph_padded_b4'
                for index, item in enumerate(iteration['rows']):
                    assert 0 <= item['accepted'] <= item['candidates'] <= 64
                    assert item['advanced'] == item['accepted'] + int(item['active'])
                    progress[index] += item['advanced']
                    assert item['logical_kv_length'] == row['length'] + progress[index]
            assert progress == [row['count'] - 1] * row['batch']
        times.append({row['id']: row['time_s'] for row in rows})
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                loads={key: dict(control_s=controls[key]['time_s'], fixed_s=times[0][key],
                                 backoff_s=times[1][key],
                                 reduction_pct=100 * (1 - times[1][key] / times[0][key]))
                       for key in controls},
                limitation='Single fixed-order samples; four-load and ABBA pending')
