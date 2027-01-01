"""Rank one observation's proposals using a video-held-out preference model."""
import cv2
import numpy as np

from portrait_echo_1008 import fit
from portrait_guided_phase import edge_strength
from portrait_phase_ensemble_1026 import local_detail, unsupported_texture
from portrait_reference_gate_1031 import features


def measurements(raw, prior, pic):
    rec = fit(raw, pic)
    detail = local_detail(pic)
    noise = unsupported_texture(prior, pic)
    edge = float(edge_strength(pic))
    sharp = features(pic)
    vector = [rec['eye'], rec['direct'], rec['train'], edge, noise, *sharp,
              *np.log1p(detail)]
    a, b = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[164:420, 112:400].astype('f')
            for im in (raw, pic)]
    for sigma in (1., 2., 4., 8.):
        x, y = (cv2.GaussianBlur(z, (0, 0), sigma) for z in (a, b))
        u, v = a-x, b-y
        aa, bb, ab = [cv2.resize(z, (2, 3), interpolation=cv2.INTER_AREA)
                      for z in (u*u, v*v, u*v)]
        corr = ab/np.sqrt((aa+.25)*(bb+.25))
        gain = np.log((bb+.25)/(aa+.25))
        vector.extend([corr.mean(), corr.min(), corr.std(), gain.mean(), gain.std()])
        a, b = x, y
    return dict(x=np.asarray(vector, float).tolist(), edge=edge, noise=noise,
                detail=detail.tolist(), eye=rec['eye'], train=rec['train'])


def utility(scores):
    """Smooth shortfall to the existing joint criteria plus observed hits."""
    values = []
    for r in scores:
        q = r['fixed']
        if not q:
            values.append(0.)
            continue
        e = np.maximum(q['energy'][:2], 1.e-6)
        c = q['score']
        margin = min(r['s']/.4, q['g']/.55, c[0]/.20, c[1]/.35,
                     1.6*min(e), 1.6/max(e))
        values.append(.5*float(margin >= 1.)+.5*np.clip(margin, 0., 1.))
    return float(np.mean(values))


def centered(rows):
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected a finite proposal matrix')
    return a-a.mean(0)


def train(groups, excluded):
    design, labels = [], []
    for video, x, y in groups:
        if video == excluded:
            continue
        if len(x) != len(y):
            raise ValueError('Misaligned training proposals')
        design.append(centered(x)/np.sqrt(len(x)))
        labels.append(centered(np.array(y)[:, None]).ravel()/np.sqrt(len(x)))
    if not design:
        raise ValueError('No training videos')
    x, y = np.vstack(design), np.concatenate(labels)
    scale = np.sqrt(np.mean(x*x, axis=0)+1.e-6)
    x /= scale
    return np.linalg.solve(x.T@x+.1*len(x)*np.eye(x.shape[1]), x.T@y)/scale


def ranking(rows, beta, anchor):
    base = rows[anchor]
    pred = centered([r['x'] for r in rows])@beta
    good = [j for j, r in enumerate(rows)
            if min(r['eye'], r['train']) >= .55 and r['noise'] <= 1.
            and np.all(np.asarray(r['detail']) >= .6*np.asarray(base['detail']))]
    return sorted(good, key=lambda j: -pred[j]), pred.tolist()

def ensemble(groups, excluded):
    """Full training fold plus models omitting one more video at a time."""
    rows = [r for r in groups if r[0] != excluded]
    videos = sorted({r[0] for r in rows})
    if len(videos) < 2:
        raise ValueError('At least two independent training videos required')
    return np.stack([train(rows, excluded), *[train(rows, v) for v in videos]])


def consensus(rows, models, anchor):
    rank, _ = ranking(rows, models[0], anchor)
    pred = centered([r['x'] for r in rows])@models.T
    middle = np.median(pred, axis=1)
    # Compare ranks only within the eligible pool.
    votes = np.zeros(len(rows), int)
    if rank:
        for col in pred.T:
            votes[max(rank, key=lambda j: col[j])] += 1
    order = sorted(rank, key=lambda j: (-votes[j], -middle[j]))
    return order, middle.tolist(), votes.tolist()


def select(raw, pics, rows, models, anchor, detect):
    from portrait_aligned_novelty_1020 import distinct
    from portrait_retain_anchor import distinct_views

    order, pred, votes = consensus(rows, models, anchor)
    diff = distinct_views(pics, raw)
    keep = []
    for j in order:
        if keep and votes[j] == 0:
            continue
        if (all(diff(k, j) and distinct(pics[k], pics[j]) for k in keep)
                and detect(pics[j]) >= .32):
            keep.append(j)
    return dict(ids=keep, pred=pred, votes=votes, anchor=anchor)


def infer(raw, predict, models, detect, calibration):
    pics = predict(raw)
    rows = [measurements(raw, pics[0], pic) for pic in pics]
    decision = select(raw, pics, rows, models, 0, detect)
    return pics, protect(decision, rows, calibration, detect(pics[0]) >= .32)

def protect(record, rows, calibration, anchor_detected):
    """Keep replacements only when calibrated sharpness and local detail agree."""
    from portrait_reference_gate_1031 import resolved
    j = record['anchor']
    base = rows[j]
    ids = [i for i in record['ids'] if i == j or
           (resolved(np.array(rows[i]['x'][5:14]), calibration)
            and np.all(np.asarray(rows[i]['detail']) >= .9*np.asarray(base['detail'])))]
    if not ids and anchor_detected and record['ids'] and min(base['eye'], base['train']) >= .55:
        ids = [j]
    return dict(record, ids=ids)