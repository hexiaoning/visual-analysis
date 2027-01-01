"""Replay selection without loading any portrait, using round 976 records."""
import json
from pathlib import Path
import sys

import numpy as np

from portrait_neighbors_977 import calibrate, choose, describe, conservative
from portrait_select_970 import fit, select


def replay(root):
    def read(name):
        return json.loads((root/name).read_text(encoding='utf-8-sig'))

    keys = read('allkeys.json')
    rows = read('frozen.json')
    audits = read('audit.json')
    results = read('results.json')
    if not len(keys) == len(rows) == len(audits) == len(results) == 122:
        raise ValueError("Incomplete evaluation")
    geo = []
    for i, key in enumerate(keys):
        source = read(f'in{i+1}.json')
        if (source['key'] != key or rows[i] != read(f'bank{i+1}.json')
                or not all(table[i]['i'] == i+1 for table in (audits, rows, results))
                or audits[i]['pairs'] or rows[i]['ids'] != [1]):
            raise ValueError("Need frozen round 976 with no distinct pairs")
        geo.append(source['geo'])
    x = np.stack([describe(r, g) for r, g in zip(rows, geo)])
    h = np.array([r['hits'] for r in results])
    groups = np.array([k[:8] for k in keys])
    history = np.arange(len(keys)) < 112
    if set(groups[history]) & set(groups[~history]):
        raise ValueError("Overlapping video groups")
    choices = np.zeros((3, len(keys)), int)
    for target in np.unique(groups):
        train = history & (groups != target)
        model = calibrate(x[train], h[train])
        beta = fit([rows[i] for i in np.flatnonzero(train)], h[train])
        for i in np.flatnonzero(groups == target):
            # Every pair failed the distinctness audit, irrespective of order.
            choices[0, i] = choose(rows[i], geo[i], model, lambda a, b: False)[0]
            choices[2, i] = conservative(rows[i], geo[i], model, lambda a, b: False)[0]
            choices[1, i] = select(rows[i], beta, lambda a, b: False)[0]
    for name, mask in [('history', history), ('dev', ~history)] + [
            (k, groups == k) for k in np.unique(groups)]:
        j = np.flatnonzero(mask)
        base = h[j, 1]
        for method, ids in zip(('neighbors', 'ridge', 'conservative'), choices):
            pred = h[j, ids[j]]
            new = pred.any(1) & ~base.any(1)
            lost = base.any(1) & ~pred.any(1)
            print(name, method, 'frames, gains, losses', pred.sum(),
                  (pred & ~base).sum(), (base & ~pred).sum(),
                  'groups, full', pred.any(1).sum(), pred.all(1).sum(),
                  'new', (j[new]+1).tolist(), 'lost', (j[lost]+1).tolist())
    diagnostics(results[:112], choices[0, :112])
    return choices


def diagnostics(results, choices):
    """Which gates separate successful proposals from the selected output?"""
    from portrait_detail_gate import joint_hits

    for i, (record, selected) in enumerate(zip(results, choices), 1):
        appearance = np.asarray(record['appearance'])
        score = np.asarray(record['score'])
        energy = np.asarray(record['energy'])
        hits = joint_hits(appearance, score, energy)
        if not np.array_equal(hits, record['hits']):
            raise ValueError("Inconsistent joint scores")
        if not hits[1:].any() or (hits[1].any() and hits[selected].any()):
            continue
        loser = selected if hits[1].any() else 1
        target = hits[1:].any(0)
        print('case', i, 'chosen', selected, 'viable', (np.flatnonzero(
            hits[1:].any(1))+1).tolist(), 'failed head', loser,
            'missing gates', failures(appearance[loser], score[:, loser],
                                      energy[:, loser], target))


def failures(appearance, score, energy, target):
    checks = (appearance, score[0] >= .20, score[1] >= .35,
              ((energy[:2] >= .625) & (energy[:2] <= 1.6)).all(0))
    labels = ('appearance', 'high', 'middle', 'energy')
    return [','.join(label for label, passed in zip(labels, checks) if not passed[j])
            for j in np.flatnonzero(target)]


if __name__ == '__main__':
    replay(Path(sys.argv[1]))