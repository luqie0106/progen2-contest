"""Independent summary of the four-process, four-load screen."""
import math
import statistics


def summarize(stages, cases):
    if set(stages) != {'A1', 'C1', 'C2', 'A2'}:
        raise ValueError('Expected all four ABBA stages')
    rows = []
    for index, case in enumerate(cases):
        samples = {}
        for stage, data in stages.items():
            if data['status'] != 'completed' or data['warmup_per_load'] != 2 or data['repeat_per_load'] != 3 or len(data['loads']) != 4:
                raise ValueError('Incomplete benchmark stage')
            load = data['loads'][index]
            if load['load_id'] != case['id'] or len(load['runs']) != 3:
                raise ValueError('Unexpected load or sample count')
            if any(not run['exact_match'] or run['same'] != run['total'] for run in load['runs']):
                raise ValueError('Complete-token mismatch')
            samples[stage] = [run['time_s'] for run in load['runs']]
            if any(not math.isfinite(v) or v <= 0 for v in samples[stage]):
                raise ValueError('Invalid timing')
        a = statistics.mean(samples['A1'] + samples['A2'])
        c = statistics.mean(samples['C1'] + samples['C2'])
        rows.append({'id': case['id'], 'integration_mean_s': a, 'combined_mean_s': c,
                     'reduction_percent': (1-c/a)*100,
                     'mirrored_reduction_percent': [
                         (1-statistics.mean(samples['C1'])/statistics.mean(samples['A1']))*100,
                         (1-statistics.mean(samples['C2'])/statistics.mean(samples['A2']))*100],
                     'raw_seconds': samples})
    a_sum = sum(row['integration_mean_s'] for row in rows)
    c_sum = sum(row['combined_mean_s'] for row in rows)
    return {'status': 'COMPLETE', 'loads': rows, 'sum_integration_means_s': a_sum,
            'sum_combined_means_s': c_sum, 'sum_reduction_percent': (1-c_sum/a_sum)*100,
            'all_regressions_below_1_percent': all(row['reduction_percent'] > -1 for row in rows),
            'note': 'One ABBA quick screen, not an official contest score or automatic integration decision.'}
