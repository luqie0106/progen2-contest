#!/usr/bin/env python3
"""Offline replay of same starting positions against a repeat-token comparator.

Reference outputs are used solely after the saved probe for evaluation. This
does not generate, change the original trajectory, or estimate execution time.
"""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.multi_token_real import check_jacobi


def analyze(result):
    check_jacobi(result)
    analysis = []
    for load in result['real_loads']:
        rows = []
        for index, reference in enumerate(load['reference_outputs']):
            row = dict(row=index, rounds=0, jacobi_accepted=0, repeat_accepted=0,
                       jacobi_first_hits=0, repeat_first_hits=0)
            for iteration in load['iterations']:
                item = iteration['rows'][index]
                if not item['active'] or not item['candidates']:
                    continue
                start = item['generated'] - item['advanced']
                if start < 1 or start + item['candidates'] > len(reference):
                    raise ValueError('Invalid saved trajectory position')
                previous = reference[start - 1]
                matched = 0
                for token in reference[start:start + item['candidates']]:
                    if token != previous:
                        break
                    matched += 1
                row['rounds'] += 1
                row['jacobi_accepted'] += item['accepted']
                row['repeat_accepted'] += matched
                row['jacobi_first_hits'] += item['accepted'] > 0
                row['repeat_first_hits'] += matched > 0
            rows.append(row)
        total = {key: sum(row[key] for row in rows) for key in rows[0] if key != 'row'}
        analysis.append(dict(id=load['id'], rows=rows, total=total))
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Explicit jacobi-probe evidence tar')
    args = parser.parse_args()
    digest = hashlib.sha256()
    with args.archive.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    with tarfile.open(args.archive) as archive:
        matches = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('/result.json')]
        if len(matches) != 1:
            raise ValueError('Expected exactly one result.json in explicit evidence tar')
        result = json.load(archive.extractfile(matches[0]))
    if result.get('stage') != 'jacobi-probe':
        raise ValueError('Expected jacobi-probe stage')
    print(json.dumps(dict(archive_sha256=digest.hexdigest(), commit=result['identity']['commit'],
                          caveat='Same saved Jacobi starting positions; repeat-token counterfactual is not a run or timing',
                          loads=analyze(result)), indent=2))


if __name__ == '__main__':
    main()
