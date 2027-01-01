"""Order a single-image candidate set before applying the duplicate veto."""
import numpy as np


def features(row):
    f = np.asarray(row['fit'], dtype=float)
    e = np.asarray(row['edge'], dtype=float)
    rms = float(row['rms'])
    if (f.shape != (6,) or e.shape != (6,) or not np.isfinite(np.r_[f, e, rms]).all()
            or (e < 0.).any() or rms < 0.):
        raise ValueError("Invalid restoration measurements")
    e = np.maximum(e, .001)
    loss = np.sqrt(np.maximum(0., 1.-f[1:]))
    gain = np.log(e[1:]/e[0])
    context = np.array([np.log(e[0]), np.log1p(rms), gain[0], loss[0]])
    signals = np.stack([gain, loss, gain**2, loss**2, gain*loss], axis=1)
    return np.column_stack([np.eye(5), signals, (signals[:, :, None]*context).reshape(5, -1)])


def fit(records, hits):
    hits = np.asarray(hits)
    if hits.shape != (len(records), 6, 4) or not len(records) or hits.dtype != np.bool_:
        raise ValueError("Expected binary six by four hit tables")
    x = np.stack([features(row) for row in records])
    y = hits[:, 1:].sum(2).astype(float)
    # Regress within-input differences so hard examples do not lower all scores.
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    x = x.reshape(-1, x.shape[-1])
    scale = np.maximum(x.std(0), .025)
    z = x/scale
    penalty = np.full(z.shape[1], len(records)*2.)
    penalty[:5] *= .10
    beta = np.linalg.solve(z.T@z+np.diag(penalty), z.T@y.ravel())
    return beta/scale


def select(row, beta, distinct):
    beta = np.asarray(beta)
    if beta.shape != (30,) or not np.isfinite(beta).all():
        raise ValueError("Invalid rank weights")
    scores = features(row)@beta
    ids = []
    for pos in np.argsort(-scores, kind='stable'):
        j = int(pos)+1
        if j != 1 and (row['fit'][j] < .55 or
                       not .90*row['edge'][1] <= row['edge'][j] <= 2.*row['edge'][1]):
            continue
        if all(distinct(j, k) for k in ids):
            ids.append(j)
    return ids


def candidates(source, model, params, beta):
    from portrait_contour_969 import screen_route
    from portrait_quadratic_966 import candidates as generate
    from portrait_retain_anchor import distinct_views

    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    pics, row = generate(source, model, params)
    row['ids'] = select(row, beta, distinct_views(pics, source))
    return pics, dict(**row, periodic=energy, guarded=False)