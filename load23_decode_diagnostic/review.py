"""List observed device activity names without guessing operator ownership."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def review(folder):
    if (folder / 'exit-code.txt').read_text().strip() != '0':
        raise ValueError('Run did not finish: inspect logs and failure.json')
    for name in ('load2_b8_l32_g256', 'load3_b4_l32_g512'):
        path = folder / name
        result = json.loads((path / 'result.json').read_text())
        if result['status'] != 'completed' or not result['outputs_match'] or result['replays_profiled'] != 8:
            raise ValueError('Missing completed window')
        events = json.loads((path / 'decode.trace.json').read_text())['traceEvents']
        rows = defaultdict(lambda: [0, 0.0])
        for event in events:
            category = str(event.get('cat', '')).lower()
            if event.get('ph') == 'X' and category in ('kernel', 'gpu_memcpy', 'gpu_memset') and 'dur' in event:
                row = rows[(category, event.get('name', ''))]
                row[0] += 1
                row[1] += float(event['dur'])
        with (path / 'observed-device-activities.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['activity_type', 'name', 'count', 'cumulative_duration_us'])
            for (category, label), (count, duration) in sorted(rows.items(), key=lambda item: -item[1][1]):
                writer.writerow([category, label, count, duration])
        count = sum(value[0] for value in rows.values())
        print(name, 'observed_device_activities=', count,
              'graph_kernel_coverage=unknown; durations are not wall time')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    review(parser.parse_args().folder)
