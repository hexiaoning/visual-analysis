"""Audit registration sensitivity without changing the original appearance gate."""
import cv2
import numpy as np
from portrait_pose_control_1012 import describe
from portrait_feature_fidelity_1051 import checks


def translation(candidate, reference):
    """Estimate one shared integer displacement from coarse gradients, without scoring detail."""
    def coarse(x):
        if x.shape != (512, 512, 3) or x.dtype != np.uint8:
            raise ValueError('expected a 512px BGR8 face')
        y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
        y = cv2.GaussianBlur(y, (0, 0), 3.)
        return np.stack([cv2.Sobel(y, -1, i, 1-i) for i in (1, 0)], -1)

    region = coarse(candidate)[176:432, 108:404]
    target = coarse(reference)[180:428, 112:400]
    score = cv2.matchTemplate(region, target, cv2.TM_CCORR_NORMED)
    if np.ptp(score) < 1.e-6:
        return 0, 0
    v, u = np.indices(score.shape)-4
    j = np.unravel_index(np.argmax(score-.0001*(u*u+v*v)), score.shape)
    return int(u[j]), int(v[j])


def registered(candidate, reference, similarity):
    """Diagnostic only. Never use the reference for rendering or ranking."""
    if not np.isfinite(similarity):
        raise ValueError('invalid similarity')
    dx, dy = translation(candidate, reference)
    aligned = np.roll(candidate, (-dy, -dx), axis=(0, 1))
    mask = np.ones((512, 512), 'f')
    mask[:4] = mask[-4:] = mask[:, :4] = mask[:, -4:] = 0
    score = checks(describe(aligned, mask), describe(reference, mask), similarity)
    return dict(offset=[dx, dy], **score)


def trials(groups, controls, seed):
    """Shuffle both references and candidate ordering. Keep labels out of the viewer."""
    import random
    rng = random.Random(seed)
    entries = []
    for group, (refs, choices) in enumerate(groups):
        if len(refs) != 2 or len(set(refs)) != 2 or not choices or set(refs) & set(choices):
            raise ValueError('two distinct hidden references required')
        for j, ref in enumerate(refs):
            entries.append((ref, choices, dict(group=group, ref=j)))
    for ref, choices, expected in controls:
        if expected is not None and expected not in choices:
            raise ValueError('missing positive control')
        entries.append((ref, choices, dict(expected=expected)))
    rng.shuffle(entries)
    public, labels = [], []
    for ref, choices, label in entries:
        if len(set(choices)) != len(choices) or not choices:
            raise ValueError('empty or duplicate choices')
        public.append(dict(token='%032x' % rng.getrandbits(128), reference=ref,
                           choices=rng.sample(list(choices), len(choices))))
        labels.append(label)
    return public, labels


def summarize(items, labels, answers):
    if not items or not len(items) == len(labels) == len(answers):
        raise ValueError('incomplete ballot')
    controls, groups = [], {}
    unsure = 0
    for item, label, ans in zip(items, labels, answers):
        selected, state = ans['selected'], ans['state']
        if (ans['token'] != item['token'] or state not in ('match', 'none', 'unsure')
                or not isinstance(selected, list) or len(set(selected)) != len(selected)
                or bool(selected) != (state == 'match') or not set(selected) <= set(item['choices'])):
            raise ValueError('invalid ballot entry')
        if 'expected' in label:
            expected = label['expected']
            controls.append(state == 'none' if expected is None else selected == [expected])
        else:
            pair = groups.setdefault(label['group'], {})
            if label['ref'] in pair:
                raise ValueError('duplicate reference')
            pair[label['ref']] = set(selected)
            unsure += state == 'unsure'
    if not groups or any(set(pair) != {0, 1} for pair in groups.values()):
        raise ValueError('missing paired references')
    pairs = [(p[0], p[1]) for p in groups.values()]
    return dict(groups=len(groups), controls=sum(controls), control_count=len(controls),
                unsure=unsure, covered=sum(bool(a) + bool(b) for a, b in pairs),
                both=sum(bool(a and b) for a, b in pairs),
                exclusive=sum(bool(a-b) and bool(b-a) for a, b in pairs))


def localized(candidate, reference, similarity):
    """Do not credit an overall match with a substantial eye or mouth substitution."""
    from portrait_patch_posterior_1142 import disagreement, patches
    base = registered(candidate, reference, similarity)
    distance = disagreement(patches(candidate), patches(reference))
    return dict(base, distance=distance, accepted=bool(base['old'] and distance <= .30))


if __name__ == '__main__':
    import json
    from pathlib import Path
    import sys
    key, votes = [json.loads(Path(p).read_text('utf-8-sig')) for p in sys.argv[1:3]]
    print(json.dumps(summarize(key['items'], key['labels'], votes), indent=2))