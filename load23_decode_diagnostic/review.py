"""Review saved short-window profile or overlap evidence without HIP."""
import argparse
import json
import math
import sys
from statistics import median
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

POSITIONS = {'load2_b8_l32_g256': (32, 160, 286),
             'load3_b4_l32_g512': (32, 287, 542)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def review_overlap(path, load):
    result = read_json(path / 'result.json')
    rows = read_json(path / 'samples.json')
    if (result['status'] != 'completed' or result['load'] != load or result['layer'] != 13
            or result['positions'] != list(POSITIONS[load]) or rows != result['samples']):
        raise ValueError('Incomplete or inconsistent overlap result')
    expected = [(position, cycle, arm) for position in POSITIONS[load]
                for cycle in range(5) for arm in ('A', 'B', 'B', 'A')]
    if [(r['position'], r['cycle'], r['arm']) for r in rows] != expected:
        raise ValueError('Incomplete or reordered A/B/B/A samples')
    if any(not math.isfinite(r['elapsed_ms']) or r['elapsed_ms'] <= 0 for r in rows):
        raise ValueError('Invalid event timing')
    for position in POSITIONS[load]:
        for arm in ('A', 'B'):
            for trial in range(3):
                check = read_json(path / ('check-%d-%s-%d.json' % (position, arm, trial)))
                if check['exact'] != [True] * 4 or check['kv_exact'] is not True:
                    raise ValueError('Branch, tail or KV comparison failed')
        cycles = []
        for cycle in range(5):
            a1, b1, b2, a2 = (r['elapsed_ms'] for r in rows
                              if r['position'] == position and r['cycle'] == cycle)
            cycles.append((a1 + a2 - b1 - b2) / 2)
        a, b = (median(r['elapsed_ms'] for r in rows if r['position'] == position and r['arm'] == arm)
                for arm in ('A', 'B'))
        print(f'{load} position={position} A={a * 1000:.2f} us B={b * 1000:.2f} us '
              f'paired_delta_median={median(cycles) * 1000:+.2f} us '
              f'B_faster_cycles={sum(x > 0 for x in cycles)}/5')


def review(folder):
    if (folder / 'exit-code.txt').read_text().strip() != '0':
        raise ValueError('Run did not finish: inspect logs and failure.json')
    mode = read_json(folder / 'execution.json')['mode']
    if mode in ('joined-layout', 'fcout-n32'):
        from layout_probe import review as review_layout
        report = review_layout(folder, mode)
        if report != read_json(folder / f'{mode}.json'):
            raise ValueError('Saved projection summary differs from offline review')
        print(json.dumps(report, indent=2))
        print('LOAD23_' + mode.upper().replace('-', '_') + '_OFFLINE_CHECK_PASS')
        return
    if mode == 'profile':
        from profile_evidence import review as review_profile
        report = review_profile(folder)
        if report != read_json(folder / 'paired-window.json'):
            raise ValueError('Saved summary differs from offline review')
        print(json.dumps(report, indent=2))
        print('LOAD23_WINDOW_OFFLINE_CHECK_PASS')
        return
    if mode != 'overlap':
        raise ValueError('Unknown diagnostic mode')
    cases_path = ROOT / 'public_test_data/public_cases.json'
    cases = {case['id']: case for case in read_json(cases_path)['loads']}
    for name in POSITIONS:
        path = folder / name
        if read_json(path / 'outputs.json') != cases[name]['reference_outputs']:
            raise ValueError('Saved public Token output differs')
        review_overlap(path, name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    review(parser.parse_args().folder)
