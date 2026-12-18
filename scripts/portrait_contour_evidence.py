"""Predict uncertainty from local color and contours in a single block observation."""
import cv2
import numpy as np

import portrait_shape_posterior as pose
from portrait_brow_eye_budget import constrain
from portrait_texture_transport import select, CAMERA

S = pose.S
LABELS = pose.aperture.LABELS + tuple('contour-'+str(k+1) for k in range(8))


def _patches(raw):
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8):
        raise ValueError('Expected a single BGR8 observation of side 32')
    # Average the two orientations at kernel level. A face turned to either
    # side can supply evidence, without averaging two different eye shapes.
    a = raw.astype(float)
    luma = a @ [0.114, 0.587, 0.299]
    red = a[:, :, 2]-a[:, :, 1]
    blue = a[:, :, 0]-a[:, :, 1]
    slope = cv2.GaussianBlur(luma, (0, 0), .92)
    fields = [(luma, 12., 1.), (luma-slope, 5., 1.),
              (red, 5., .55), (blue, 5., .35)]
    patches = []
    for box in (np.s_[10:18, 8:24], np.s_[14:22, 11:21], np.s_[19:27, 9:23]):
        normalized = []
        for field, noise, strength in fields:
            t = field[box]
            z = (t-t.mean())/np.sqrt(t.var()+noise*noise)
            normalized.append(np.stack([z.ravel(), z[:, ::-1].ravel()])*strength/np.sqrt(t.size))
        patches.append(np.concatenate(normalized, 1))
    return patches


def _similar(a, b):
    dot = a[:, 0] @ b[:, 0].T
    reflected = a[:, 0] @ b[:, 1].T
    d = (a[:, 0]**2).sum(1)[:, None]+(b[:, 0]**2).sum(1)
    return sum(.18*s+.5*np.exp(-.9*np.maximum(0., d-2*s)) for s in (dot, reflected))


def _predict(train, targets, test):
    out = np.empty((len(test), 6))
    for i, dims in enumerate(([0, 1], [2], [3, 4, 5])):
        x, z = [np.array([u[i] for u in rows]) for rows in (train, test)]
        kernel = _similar(x, x)
        y = targets[:, dims]
        loc = y.mean(0)
        coeff = np.linalg.solve(kernel+.32*np.eye(len(x)), y-loc)
        out[:, dims] = loc+_similar(z, x)@coeff
    return out


def fit(raw, measurements, calibration, parents, truth):
    """Separate training portraits from those used to shrink decoder residuals."""
    train = [_patches(p) for p in raw]
    held = [_patches(p) for p in calibration]
    m, p, t = [np.asarray(a, float)/S for a in (measurements, parents, truth)]
    if (len(train) < 32 or m.shape != (len(train), 6) or len(held) < 24
            or p.shape != (len(held), 5, 6) or t.shape != (len(held), 6)
            or not all(np.isfinite(x).all() for x in (m, p, t))):
        raise ValueError('Invalid paired geometry')
    guess = _predict(train, m, held)
    base = p.mean(1)
    error = t-base
    direction = guess-base
    # Shrink the adjustment towards zero when the external prediction
    # carries little information beyond the five decoder measurements.
    u = direction-direction.mean(0)
    weight = np.clip((u*error).sum(0)/((u*u).sum(0)+2.), 0., .85)
    bias = (error-weight*direction).mean(0)*len(held)/(len(held)+12.)
    residual = error-bias-direction*weight
    return dict(images=np.stack(raw), targets=m, weight=weight, bias=bias, residual=residual)


def center(raw, states, bank):
    query = _patches(raw)
    guide = _predict([_patches(q) for q in bank['images']], bank['targets'], [query])[0]
    base = states.mean(0)
    return base+np.clip((guide-base)*bank['weight']+bank['bias'], -.8, .8)


def support(mean, residual):
    # Cover separate sources of ambiguity as well as observed correlations.
    # Recombine observed eye, nose and mouth residuals while preserving the
    # joint mouth width, opening and curvature of each example.
    limit = np.quantile(abs(residual), .975, axis=0)
    z = np.clip(residual, -limit, limit)
    rng = np.random.default_rng(713)
    crossed = np.column_stack([z[rng.permutation(len(z)), part] for part in
                               (slice(2), slice(2, 3), slice(3, 6))])
    directions = np.vstack([np.eye(6), -np.eye(6)])
    return mean+np.vstack([z, crossed, 1.7*directions*limit])


def propose(states, target, goals, response, history):
    # Invert the measured response with a strain penalty. Include the
    # coupled brow/lid constraint *before* choosing a parent or direction.
    conv = np.linalg.solve(response.T@response+.04*np.eye(6), response.T)
    pool = np.vstack([target, goals])
    efforts = []
    for state in states:
        cap = pose._limits(state)
        moves = np.clip((pool-state)@conv, -cap, cap)
        moves[:, :2] = [constrain(row, state*S)[:2] for row in moves]
        efforts.append(moves)
    moves = np.array(efforts)
    points = (states[:, None]+moves@response).reshape(-1, 6)
    cost = .002*np.mean(moves.reshape(-1, 6)**2, axis=1)
    if not history:
        score = np.mean((points-target)**2, axis=1)+cost
    else:
        seen = np.vstack([states, [h['actual'] for h in history]])
        dist = pose._distance(goals, seen).min(1)
        after = np.minimum(pose._distance(points, goals), dist)
        # Take turns protecting the bulk and the least covered region.
        power = 2 if len(history) % 2 == 0 else 5
        score = (after**power).mean(1)**(1./power)+cost
        tried = np.array([h['predicted'] for h in history])
        score += .03*np.maximum(0., .48-pose._distance(points, tried).min(1))
    idx = int(score.argmin())
    return idx//len(pool), moves.reshape(-1, 6)[idx].copy(), points[idx]


def sample(raw, parents, bank, response, infer, render):
    if len(parents) != 5 or np.shape(response) != (6, 6) or not np.isfinite(response).all():
        raise ValueError('Expected five parents and a 6 by 6 response')
    pts = [pose.stats.locate(p, infer) for p in parents]
    states = np.stack([pose.stats.measurements(q) for q in pts])/S
    mean = center(raw, states, bank)
    goals = support(mean, bank['residual'])
    bases = [pose.atlas._basis(q, s*S) for q, s in zip(pts, states)]
    history = []
    for _ in range(8):
        mat = response
        if history:
            u = np.array([q['motion'] for q in history])
            v = np.array([q['actual']-states[q['parent']] for q in history])
            mat = np.linalg.solve(u.T@u+3.*np.eye(6), u.T@v+3.*response)
        j, move, _ = propose(states, mean, goals, mat, history)
        for _ in range(12):
            draft = pose.atlas._warp(parents[j], bases[j], move*S)
            if draft is not None:
                break
            move *= .78
        if draft is None:
            raise ArithmeticError('Unstable deformation')
        pic = render(draft)
        actual = pose.stats.measurements(pose.stats.locate(pic, infer))/S
        record = dict(parent=j, center=mean.tolist(), motion=move.tolist(),
                      predicted=(states[j]+move@mat).tolist(), actual=actual.tolist())
        history.append(record)
        yield pic, {k: v[:] if isinstance(v, list) else v for k, v in record.items()}


def variants(raw, parents, bank, response, infer):
    if not all(CAMERA.contains(raw, p) for p in parents):
        raise ValueError('The five crops must reproduce one input')
    yield from sample(raw, parents, bank, response, infer,
                      lambda draft: pose.project_face(raw, parents[0], draft))


def predict(raw, guides, upsample, decode, bank, response, infer, *, high_recall=False):
    parents = list(pose.aperture.predict(raw, guides, upsample, decode))
    pics = parents+[q for q, _ in variants(raw, parents, bank, response, infer)]
    choice = select(pics, infer)
    return [(LABELS[i], pics[i]) for i in choice['expanded' if high_recall else 'ids']]
