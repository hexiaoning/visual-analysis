"""Summarize an exported local appearance review without treating blanks as misses."""
import argparse
import json
from pathlib import Path


def summarize(mapping, review):
    if (review.get('version') != 1136 or len(mapping) != 24
            or sorted(x['row'] for x in mapping) != list(range(24))
            or len(review.get('answers', [])) != len(mapping)):
        raise ValueError('unexpected review version or size')
    totals = dict(rated=0, none=0, distractor=0, anchor=0, selected=0, pool=0)
    rows = []
    for meta, votes in zip(mapping, review['answers']):
        if (sorted(meta['order']) != list(range(5))
                or not set(meta['selected']) <= set(range(4))
                or not isinstance(votes, list)
                or any(type(x) is not int or x not in range(-1, 5) for x in votes)
                or len(set(votes)) != len(votes) or (-1 in votes and len(votes) != 1)):
            raise ValueError('invalid review response or mapping')
        if not votes:
            continue
        mapped = {meta['order'][j] for j in votes if j >= 0}
        result = dict(rated=True, none=not mapped, distractor=4 in mapped,
                      anchor=0 in mapped, selected=bool(mapped.intersection(meta['selected'])),
                      pool=bool(mapped.intersection(range(4))))
        for k, value in result.items():
            totals[k] += int(value)
        rows.append(dict(row=meta['row'], choices=sorted(mapped), **result))
    return dict(totals=totals, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mapping', type=Path)
    parser.add_argument('review', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.mapping.read_text(encoding='utf8')),
                               json.loads(args.review.read_text(encoding='utf8'))), indent=2))