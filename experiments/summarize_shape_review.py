"""Unmask complete shape-review ratings without replacing the frozen model gates."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.review_shape_edits import sha


def summarize(directory, ratings_path):
    """Count all ratings, including uncertain cases and known-geometry controls."""
    read = lambda name: json.loads((directory / name).read_text())
    protocol, key = read('protocol.json'), read('key.json')
    ratings = json.loads(ratings_path.read_text())
    if len({r['case'] for r in key}) != len(key):
        raise ValueError('Duplicate key case')
    if len({r['case'] for r in ratings}) != len(ratings):
        raise ValueError('Duplicate rating')
    if {r['case'] for r in ratings} != {r['case'] for r in key}:
        raise ValueError('Rate every case exactly once')
    if any(r['rating'] not in protocol['labels'] for r in ratings):
        raise ValueError('Invalid rating')
    by_case = {r['case']: r for r in ratings}
    joined = [{**k, **by_case[k['case']]} for k in key]
    groups = {}
    for kind, arm in [('edit', 0), ('edit', 1), ('identity', None), ('gamma', None)]:
        rows = [r for r in joined if r['kind'] == kind and (arm is None or r['arm'] == arm)]
        counts = Counter(r['rating'] for r in rows)
        groups[f'{kind}_{arm}' if arm is not None else kind] = {
            'count': len(rows), **{label: counts[label] for label in protocol['labels']}}
    return {'reviewer': protocol['reviewer'], 'groups': groups,
            'models': protocol['models'], 'ratings_sha256': sha(ratings_path),
            'protocol_sha256': sha(directory / 'protocol.json'),
            'key_sha256': sha(directory / 'key.json'),
            'summarizer_sha256': sha(Path(__file__)),
            'promotion': False, 'rows': joined,
            'limitations': protocol['limitations'] + [
                'Same means no clear visible outline change, not certified geometric invariance',
                'No new acceptance threshold; exploratory ratings cannot overturn the frozen decisions']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--ratings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory, args.ratings)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
