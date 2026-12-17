"""Recover additional whole-face hypotheses from consistent motion across transforms."""
from itertools import combinations

import numpy as np

import portrait_exposure_states as temporal
import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
from portrait_screen_hypotheses import _bytes, _check


def agreement(frames):
    """Find the strongest common temporal change, allowing whole-sequence reversal."""
    if frames.shape != (4, 4, 192, 192) or not np.isfinite(frames).all():
        raise ValueError('Expected four finite predictions of four time states')
    region = frames[:, :, 57:152:2, 44:148:2]
    change = (region-region[:, ::-1]).reshape(4, -1)
    gram = change @ change.T
    a, b = max(combinations(range(4), 2), key=lambda pair: abs(gram[pair]))
    if gram[a, b] == 0:
        return None
    other = frames[b, ::-1] if gram[a, b] < 0 else frames[b]
    return (frames[a]+other)*.5


def branches(raw, model):
    """Reuse the same four network passes for both interpretations."""
    plane, frames = temporal.predictions(raw, model)
    original = temporal.orient(frames).mean(axis=0)

    def views(pred):
        return list(temporal.render(raw, 255.*(pred-plane), 1.5, 1.8))

    pair = agreement(frames)
    return views(original), views(pair) if pair is not None else None


def supplement(raw, sequence, existing):
    """Preserve the original set, adding only distinct supported endpoints."""
    _check(raw)
    rows = list(existing)
    if not rows or len(rows) >= 4 or sequence is None:
        return rows
    if len(sequence) != 4:
        raise ValueError('Expected four temporal views')
    for p in sequence:
        _check(p)
    original = float(shared.band(raw, (.65, 2.2))[180:399, 134:376].std())
    stack = np.stack(sequence).astype(np.float32)
    center = np.average(stack, axis=0, weights=np.float32([1, 2, 2, 1]))
    for end in (0, 3):
        if len(rows) >= 4:
            break
        # Start near the measured exposure, stopping at the first supported new look.
        for scale in (.55, .70, .85, 1., 1.20, 1.45):
            photo = _bytes(center+scale*(stack[end]-center))
            if not all(detail.different(q, photo) and detail.different(photo, q) for _, q, _ in rows):
                continue
            path = _bytes(center+scale*(stack-center))
            record = detail.assess(raw, path, end, photo, original)
            if record is None:
                continue
            record.update(condition='motion-consensus', spread_factor=scale,
                          exposure=_bytes(np.average(path, axis=0, weights=[1, 2, 2, 1])))
            rows.append((130+end, photo, record))
            break
    return rows