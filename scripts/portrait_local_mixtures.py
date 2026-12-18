"""Sample missing subpixel details from conditional mixtures before decoding."""
from itertools import combinations

import cv2
import numpy as np

import portrait_aperture_regression as aperture
import portrait_appearance_separation as separation
import portrait_local_eigenmodes as local
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera
from portrait_visible_expansion import expand

LABELS = aperture.LABELS + tuple(f'{s}-{j+1}' for s in ('mixture', 'wide') for j in range(4))


def _weights(distance, directions, effective):
    """Entropy-temperature search with a lower bound on effective sample size."""
    n = len(distance)
    if (distance.shape != (n,) or directions.shape != (4, n) or
            not 2 <= effective <= n or not np.isfinite(distance).all() or
            not np.isfinite(directions).all()):
        raise ValueError('Invalid local conditional scores')
    score = directions - .65*(distance-distance.min())/max(distance.std(), .05)
    score -= score.max(1, keepdims=True)
    lo, hi = np.zeros((4, 1)), np.full((4, 1), 24.)
    for _ in range(20):
        beta = (lo+hi)*.5
        p = np.exp(beta*score)
        p /= p.sum(1, keepdims=True)
        ok = (p*p).sum(1, keepdims=True) <= 1./effective
        lo, hi = np.where(ok, beta, lo), np.where(ok, hi, beta)
    p = np.exp(lo*score)
    return p/p.sum(1, keepdims=True)


def _modes(bank, obs, region, count=72):
    # Query-adaptive alignment of the two eyes together, the nose and the mouth.
    training, values = bank
    patches, query, scale, ids, flip = local._neighbors(
        training, obs, local.REGIONS[region], count, provenance=True)
    center, residual, kernel, window = local._residuals(patches, query, scale)
    labels = np.array(values[ids], dtype=float)
    labels[flip, 6] *= -1
    labels[flip, 9] *= -1
    z = np.clip((labels-labels.mean(0))/np.maximum(labels.std(0), .01), -3., 3.)
    # Subtract the expression predictable from the visible blocks.
    z -= z.mean(0)
    z -= kernel@np.linalg.solve(kernel+.45*np.eye(count), z)
    z /= np.maximum(z.std(0), .25)
    if region == 0:
        opening = z[:, 0]-.16*z[:, 1]
        gaze = z[:, 6]+.22*z[:, 9]
        directions = np.stack([opening, -opening, gaze, -gaze])
    elif region == 1:
        width, side = z[:, 2], z[:, 9]
        directions = np.stack([width, -width, -side, side])
    else:
        width, gap, arc, light = z[:, [3, 4, 5, 8]].T
        # A light interior is only a cue. No direction asserts visible teeth.
        directions = np.stack([gap+.85*light, -gap-.3*width,
                               gap-.85*light-.35*arc, arc+.35*width-.2*gap])
    h, w = query.shape
    low = patches.reshape(count, h, 4, w, 4).mean((2, 4))
    distance = np.mean((local._normalize(low)[0]-query)**2, axis=(1, 2))
    return center.reshape(window.shape), residual, window, directions, distance


def _estimate(parts, effective):
    center, residual, weight, directions, distance = parts
    membership = _weights(distance, directions, effective)
    offset = (membership@residual).reshape(4, *weight.shape)
    return center, offset, weight


def _validate(bank):
    if (len(bank) != 2 or not isinstance(bank[0], np.ndarray) or
            bank[0].dtype != np.uint8 or bank[0].ndim != 3 or
            bank[0].shape[1:] != (128, 128) or len(bank[0]) < 72 or
            np.shape(bank[1]) != (len(bank[0]), 12) or not np.isfinite(bank[1]).all()):
        raise ValueError('Expected 72 or more paired luminance and shape records')


def _null(field):
    """Remove the block DC component for each 4x4 subpixel region."""
    h, w = field.shape[-2:]
    x = field.reshape(*field.shape[:-2], h//4, 4, w//4, 4)
    return (x-x.mean((-3, -1), keepdims=True)).reshape(field.shape)

def guides(raw, original, bank, params):
    """Build two strengths of the same four explanations of the missing signal."""
    _validate(bank)
    obs = local._luma(raw)
    if not BlockMeanCamera(16).contains(raw, original):
        raise ValueError('Inconsistent base guide')
    if (np.shape(params) != (3, 2) or not np.isfinite(params).all() or
            any(not 2 <= n <= 72 or not 0 < g <= 2.6 for n, g in params)):
        raise ValueError('Expected three positive mixture bandwidths and amplitudes')
    smooth = cv2.resize(obs, (128, 128), interpolation=cv2.INTER_CUBIC)
    base = cv2.cvtColor(cv2.resize(original, (128, 128), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype('f')
    mass = np.zeros_like(base)
    correction = np.zeros_like(base)
    modes = np.zeros((4, 128, 128), 'f')
    for i, (l, r, t, b) in enumerate(local.REGIONS):
        region = np.s_[4*t:4*b, 4*l:4*r]
        n, g = params[i]
        center, offset, window = _estimate(_modes(bank, obs, i), n)
        correction[region] += _null(center+smooth[region]-base[region])*window
        modes[:, region[0], region[1]] += _null(g*offset)*window
        mass[region] += window
    # The wider branch tests the tail of the same conditional mixture.
    for strength in (1., 3.):
        for field in modes:
            delta = _null((.8*correction+strength*field)/np.maximum(1., mass))
            high = cv2.resize(np.clip(delta, -58., 58.), (512, 512), interpolation=cv2.INTER_CUBIC)
            draft = np.clip(np.rint(original+high[..., None]), 0, 255).astype('u1')
            yield project_face(raw, original, draft)


def variants(raw, anchor, bank, upsample, decode, params):
    from portrait_detail_branches import restore

    if not BlockMeanCamera(16).contains(raw, anchor):
        raise ValueError('Expected an anchor registered to the input')
    guide = restore(raw, upsample)
    for view in guides(raw, guide, bank, params):
        proposal = decode(view)
        if proposal.shape != anchor.shape or proposal.dtype != np.uint8:
            raise ValueError('Invalid decoder output')
        # Use the full nonlinear output inside the editable region. No detail
        # from an unrelated clear photograph is copied to the final image.
        yield project_face(raw, anchor, proposal)


def select(pics, infer):
    if len(pics) != 13:
        raise ValueError('Expected five baseline and eight conditional decodes')
    camera = BlockMeanCamera(16)
    raw = camera.forward(pics[0])
    if not all(camera.contains(raw, p) for p in pics):
        raise ValueError('Input replay mismatch')
    graph = separation.choose(pics, infer)
    good = np.array([d['eligible'] for d in graph['diagnostics']])
    distance = np.array(graph['distances'])
    edges = np.array(graph['edges'])
    pool = np.flatnonzero(good).tolist()
    core = graph['core']
    # Give each branch family equal influence when estimating uncovered views.
    def risk(ids):
        missed = distance[:, ids].min(1)
        values = [missed[g][good[g]] for g in (slice(5), slice(5, 9), slice(9, 13))]
        cost = [a.mean()+.5*a.max() for a in values if len(a)]
        return float(np.mean(cost)), len(ids), ids

    legal = [ids for n in range(1, min(5, len(pool))+1)
             for ids in combinations(pool, n) if all(edges[i, j] for i, j in combinations(ids, 2))]
    same = min((s for s in legal if len(s) == len(core)), key=risk)
    protected = min((s for s in legal if set(core).issubset(s)), key=risk)
    graph.update(old=core, ids=list(protected), equal=list(same),
                 flexible=list(min(legal, key=risk)))
    graph['expanded'] = expand(graph)
    return graph


def predict(raw, bank, upsample, decode, params, infer, *, high_recall=False):
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents+list(variants(raw, parents[0], bank, upsample, decode, params))
    result = select(pics, infer)
    return [(LABELS[i], pics[i]) for i in result['expanded' if high_recall else 'ids']]
