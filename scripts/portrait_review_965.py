"""Blind multi-candidate reviews, separate controls, and out-of-video ranking."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np


def train(features, hits):
    """Fit within-input relative coverage with centered targets."""
    if (features.ndim != 3 or hits.shape != (*features.shape[:2], 4)
            or not len(features) or not np.isfinite(features).all() or hits.dtype != bool):
        raise ValueError("Expected grouped examples")
    x = features-features.mean(1, keepdims=True)
    scale = np.maximum(.02, x.std((0, 1)))
    a = (x/scale).reshape(-1, x.shape[-1])
    y = hits.mean(2)
    b = (y-y.mean(1, keepdims=True)).ravel()
    return np.linalg.solve(a.T@a+len(a)*.4*np.eye(a.shape[1]), a.T@b)/scale


def crossfit(videos, features, hits):
    groups = np.asarray(videos)
    if groups.shape != (len(features),) or len(set(groups)) < 2:
        raise ValueError("Need independent videos")
    out = np.zeros(features.shape[:2])
    for group in sorted(set(groups)):
        test = groups == group
        out[test] = features[test]@train(features[~test], hits[~test])
    return out


def features(images, original):
    """Normalized detail statistics and agreement to other proposals. No reference input."""
    import cv2
    def measure(pic):
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        roi = y[107:260, 75:245]
        levels = [roi]+[cv2.GaussianBlur(roi, (0, 0), s) for s in (.8, 2., 5.)]
        return np.stack([(a-b).ravel() for a, b in zip(levels, levels[1:])])
    signal = np.stack([measure(p) for p in [original, *images]])
    energy = np.linalg.norm(signal, axis=2)
    unit = signal/np.maximum(energy[..., None], .001)
    agreement = np.einsum('ibd,jbd->ijb', unit, unit)
    delta = np.log((energy[1:]+1.)/(energy[:1]+1.))
    x = np.column_stack([delta, np.abs(delta), agreement[1:, 0],
                         agreement[1:, 1:].mean(1), agreement[1:, 1:].min(1)])
    context = np.log1p(energy[0]/100.)
    matrix = np.column_stack([x, np.eye(len(x))])
    return np.column_stack([matrix, (matrix[:, :, None]*context).reshape(len(x), -1)])


def bundle(groups, controls, seed):
    rng = random.Random(seed)
    items, photos, key = [], {}, []
    def add(photo):
        code = hashlib.sha256(photo.encode('ascii')).hexdigest()
        photos[code] = photo
        return code
    for name, refs, candidates, pairs, selected in groups:
        ids = [add(p) for p in candidates]
        if len(set(ids)) != len(ids) or len(refs) != 4 or not 0 <= selected < len(ids):
            raise ValueError("Invalid candidate group")
        token = '%032x' % rng.getrandbits(128)
        for j, ref in enumerate(refs):
            order = rng.sample(ids, len(ids))
            items.append(dict(input=token, reference=add(ref), choices=order))
            key.append(dict(name=name, ref=j, pairs=pairs, ids=ids, selected=selected))
    for kind, ref, options in controls:
        if kind not in ('positive', 'negative') or (ref in options) != (kind == 'positive'):
            raise ValueError("Invalid control")
        items.append(dict(input='%032x' % rng.getrandbits(128), reference=add(ref),
                          choices=rng.sample([add(p) for p in options], len(options))))
        key.append(dict(control=kind))
    perm = rng.sample(range(len(items)), len(items))
    public = [items[i] for i in perm]
    return dict(items=public, photos=photos), dict(items=public, labels=[key[i] for i in perm])


def summarize(key, answers):
    if len(answers) != len(key['items']) or len(answers) != len(key['labels']):
        raise ValueError("Incomplete review")
    groups, controls, primary, unsure = {}, {}, 0, 0
    for row, item, label in zip(answers, key['items'], key['labels']):
        if any(row.get(k) != v for k, v in item.items()):
            raise ValueError("Review order or images changed")
        state, chosen = row['state'], row['selected']
        if (state not in ('match', 'none', 'unsure') or not isinstance(chosen, list)
                or (state == 'match') != bool(chosen) or len(set(chosen)) != len(chosen)
                or not set(chosen) <= set(item['choices'])):
            raise ValueError("Invalid or unfinished answer")
        if 'control' in label:
            kind = label['control']
            ok = item['reference'] in chosen if kind == 'positive' else state == 'none'
            controls.setdefault(kind, []).append(ok)
            continue
        unsure += state == 'unsure'
        primary += label['ids'][label['selected']] in chosen
        refs, _ = groups.setdefault(label['name'], ({}, label['pairs']))
        refs[label['ref']] = set(chosen)
    hits = full = dual = total = 0
    for refs, pairs in groups.values():
        if len(refs) != 4:
            raise ValueError("Incomplete reference group")
        hits += sum(map(bool, refs.values()))
        full += all(refs.values())
        for a, b in pairs:
            total += 1
            # Each reference needs its own exclusive match.
            dual += bool(refs[a]-refs[b]) and bool(refs[b]-refs[a])
    return dict(references=len(groups)*4, hits=hits, primary=primary, unsure=unsure,
                groups=len(groups), full=full, pairs=total, dual=dual,
                controls={k:[sum(v), len(v)] for k, v in controls.items()})


if __name__ == '__main__':
    import sys
    print(json.dumps(summarize(*(json.loads(Path(p).read_text('utf-8-sig'))
                                 for p in sys.argv[1:3])), indent=2))