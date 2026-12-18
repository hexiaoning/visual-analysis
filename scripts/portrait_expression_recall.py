"""Protect existing coverage while adding distinct expressions and softening the rim."""
from itertools import combinations
import numpy as np
import portrait_expression_sampler as sampler
from portrait_preimage import BlockMeanCamera

CAMERA = BlockMeanCamera(16)
REGION = np.s_[128:416, 128:384]


def extend(record):
    """Largest compatible subset of new variants, ranked by coverage gain."""
    ids = list(record['baseline'])
    states = np.array(record['states'], float)
    n = len(states)
    good = np.array([v['eligible'] for v in record['diagnostics']])
    adj = np.asarray(record['edges'])
    if (not 13 <= n <= 21 or not ids or len(set(ids)) != len(ids)
            or states.shape != (n, 9) or not np.isfinite(states).all()
            or adj.shape != (n, n) or adj.dtype != bool or not np.array_equal(adj, adj.T)
            or adj.diagonal().any() or good.shape != (n,) or good.dtype != bool
            or any(type(i) is not int or not 0 <= i < 13 or not good[i] for i in ids)
            or not all(adj[i, j] for i, j in combinations(ids, 2))):
        raise ValueError('Invalid starting set or quality graph')
    available = [i for i in range(13, n) if good[i] and adj[i, ids].all()]
    cost = sampler._distance2(states[good], states)
    def rank(extra):
        d = cost[:, ids+list(extra)].min(1)
        return float(d.mean()+.3*d.max()), extra
    for size in range(len(available), 0, -1):
        eligible = (q for q in combinations(available, size)
                    if all(adj[i, j] for i, j in combinations(q, 2)))
        best = min(eligible, key=rank, default=None)
        if best:
            return ids+list(best)
    return ids


def soften(raw, anchor, image):
    """Recover a continuous boundary without altering a single observed block."""
    if (anchor.shape != (512, 512, 3) or image.shape != anchor.shape
            or not all(CAMERA.contains(raw, q) for q in (anchor, image))):
        raise ValueError('Inconsistent preimages')
    if np.array_equal(image, anchor):
        return image.copy()
    y, x = np.indices((288, 256), dtype='f')
    distance = np.minimum.reduce([x, y, 255.-x, 287.-y])
    # Replace discontinuous block weights by a smooth transition crossing
    # the inner join. Protect the entire region beyond the outside edge.
    a = np.clip((distance-2.)/29., 0., 1.)
    a = (a*a*(3.-2.*a))[..., None]
    base = anchor[REGION]
    draft = np.rint(base+a*(image[REGION].astype('f')-base)).astype('u1')
    out = anchor.copy()
    out[REGION] = CAMERA.project_smooth(raw[8:26, 8:24], draft, preserve=distance < 3., feather=9.)
    return out


def finish(raw, pics, rec, infer):
    """Re-check actual differences after blending. Revert any invalid join."""
    indices = extend(rec)
    originals = [pics[i] for i in indices]
    proposals = [soften(raw, pics[0], p) for p in originals]
    # Compare quality to the same neutral face even when not selected.
    allpics = [pics[0]]+proposals+originals
    saved = np.asarray(rec['points'], dtype=np.float32)
    if saved.shape != (len(pics), 98, 2) or not np.isfinite(saved).all():
        raise ValueError('Missing measured coordinates')
    points = [saved[0]]+[sampler.contour.pose.stats.locate(p, infer) for p in proposals]
    points.extend(saved[i] for i in indices)
    states, graph = sampler.graph(allpics, points)
    positions = list(range(1+len(indices), 1+2*len(indices)))
    def valid(js):
        return (all(graph['diagnostics'][i]['eligible'] for i in js)
                and all(graph['edges'][i][j] for i, j in combinations(js, 2)))
    if not valid(positions):
        raise ValueError('Inconsistent source measurements')
    if valid(list(range(1, 1+len(indices)))):
        positions = list(range(1, 1+len(indices)))
    else:
        for k in range(len(indices)):
            trial = positions[:]
            trial[k] = 1+k
            if valid(trial):
                positions = trial
    return [allpics[j] for j in positions], dict(
        ids=indices, blended=[i <= len(indices) for i in positions],
        points=[points[i].tolist() for i in positions], states=states[positions].tolist())


def predict(raw, guides, upsample, decode, bank, response, model, infer, *, high_recall=True):
    c = sampler.contour
    parents = list(c.pose.aperture.predict(raw, guides, upsample, decode))
    pics = parents+[p for p, _ in c.variants(raw, parents, bank, response, infer)]
    pts = [c.pose.stats.locate(p, infer) for p in pics]
    offered, rec = sampler.search(raw, pics, pts, bank, model, infer)
    if not high_recall:
        rec = dict(rec, diagnostics=[dict(q, eligible=q['eligible'] and i < 13)
                                      for i, q in enumerate(rec['diagnostics'])])
    result, info = finish(raw, offered, rec, infer)
    return [(sampler.LABELS[i], q) for i, q in zip(info['ids'], result)]
