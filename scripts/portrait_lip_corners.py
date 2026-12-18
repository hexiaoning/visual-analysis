"""Bounded bilateral lip-corner hypotheses for aligned single-image portraits."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
import portrait_shape_statistics as geometry
from portrait_shape_atlas import SCALES


def _ease(t):
    z = np.clip(t, 0., 1.)
    return z*z*(3.-2.*z)


def _flow(points):
    _, u, down, scale = geometry.frame(points)
    left, right = points[76], points[82]
    width = float((right-left)@u)/scale
    if not 42. <= width <= 176.:
        raise ValueError('Invalid mouth width')
    yy, xx = np.mgrid[0:512, 0:512].astype('f')
    def project(origin, direction):
        return ((xx-float(origin[0]))*direction[0]+(yy-float(origin[1]))*direction[1])/scale
    horizontal = np.zeros_like(yy)
    vertical = np.zeros_like(yy)
    # Give each corner a plateau, a smooth cheek transition, and a fixed
    # central strip. The two supports cannot cross the facial midline.
    for sign, corner in ((-1, left), (1, right)):
        out = sign*project(corner, u)
        y = project(corner, down)
        inward = min(width*.4, 54.)
        weight = (_ease((out+inward)/(inward-5.))*_ease((52.-out)/43.)
                  *_ease((52.-np.abs(y))/39.))
        horizontal += sign*weight
        vertical += weight
    return horizontal, vertical, np.float32(u*scale), np.float32(down*scale), width


def _transport(image, basis, spread, rise):
    horizontal, vertical, u, down, _ = basis
    # Inverse map of a stationary velocity, with explicit determinant bounds.
    vec = rise*vertical[..., None]*down-spread*horizontal[..., None]*u
    lattice = np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0)
    for factor in (1., .8, .6, .4, .2):
        flow = np.float32(vec*(factor/8.))
        for _ in range(3):
            flow += cv2.remap(flow, lattice+flow, None, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        dx = np.diff(flow, axis=1)[:-1]
        dy = np.diff(flow, axis=0)[:, :-1]
        determinant = (1.+dx[..., 0])*(1.+dy[..., 1])-dx[..., 1]*dy[..., 0]
        if determinant.min() >= .50 and determinant.max() <= 2.:
            result = cv2.remap(image, lattice+flow, None, cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
            return result, np.array([spread, rise])*factor
    raise ValueError('Could not constrain corner motion')


def proposals(anchor, points):
    basis = _flow(points)
    width = basis[-1]
    spread = min(12., width*.113)
    rise = min(8., width*.085)
    for a, b in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
        yield _transport(anchor, basis, a*spread, b*rise)


def _project(raw, anchor, draft):
    """Keep unedited blocks intact, including those between the two corners."""
    camera = BlockMeanCamera(16)
    changed = np.any(draft != anchor, axis=-1).reshape(32, 16, 32, 16).any(axis=(1, 3))
    if not changed.any():
        return anchor.copy()
    out = anchor.copy()
    # Separated block groups get separate corrections. Do not move exposure
    # across the fixed strip between corners.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed.astype('u1'))
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        crop = np.s_[16*y:16*(y+h), 16*x:16*(x+w)]
        local = camera.project_smooth(raw[y:y+h, x:x+w], draft[crop])
        mask = np.repeat(np.repeat(labels[y:y+h, x:x+w] == i, 16, 0), 16, 1)
        np.copyto(out[crop], local, where=mask[..., None])
    return out


def pool(raw, anchor, infer):
    camera = BlockMeanCamera(16)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8 or not camera.contains(raw, anchor)):
        raise ValueError('Need one 32px area observation and its 512px hypothesis')
    points = geometry.locate(anchor, infer)
    yield 0, anchor, 0., np.zeros(2)
    for j, (draft, step) in enumerate(proposals(anchor, points), 1):
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        output = _project(raw, anchor, draft)
        if not camera.contains(raw, output):
            raise ArithmeticError('Failed exact replay')
        yield j, output, cost, step


def distinct(a, b):
    """Thresholds on re-detected shape in units of normalized interocular distance."""
    diff = np.abs(a-b)
    return diff[3] >= .9 or diff[5] >= .75


def representatives(states, costs, strengths):
    """Anchor plus at most two mutually separated, low-correction alternatives."""
    from itertools import combinations

    z = np.asarray(states, float)
    n = len(z)
    if (not 1 <= n <= 5 or z.shape != (n, 6)
            or np.shape(costs) != (n,) or np.shape(strengths) != (n,)
            or not all(np.isfinite(x).all() for x in (z, costs, strengths))
            or min(costs) < 0 or min(strengths) < 0):
        raise ValueError('Invalid candidate measurements')
    eligible = [0]+[j for j in range(1, n) if costs[j] <= 3.
                    and 0. < .88*strengths[0] <= strengths[j] <= 1.12*strengths[0]]
    dist = np.linalg.norm(z[:, None, [3, 5]]-z[None, :, [3, 5]], axis=-1)
    best = None
    for count in range(min(3, len(eligible))):
        for extras in combinations(eligible[1:], count):
            ids = (0,)+extras
            if not all(distinct(z[i], z[j]) for i, j in combinations(ids, 2)):
                continue
            gap = dist[np.ix_(eligible, ids)].min(axis=1)
            key = float(gap.max()+gap.mean()), sum(costs[i] for i in ids), ids
            if best is None or key < best:
                best = key
    return best[-1]


def select(rows, infer):
    from portrait_texture_alignment import descriptors

    states = np.stack([geometry.measurements(geometry.locate(p, infer))/SCALES for _, p, _, _ in rows])
    strengths = [float(descriptors(p)[4].std()) for _, p, _, _ in rows]
    return representatives(states, [z[2] for z in rows], strengths), states, strengths


def predict(raw, detail, decode, infer):
    from portrait_detail_branches import restore

    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError('Expected a 32px area observation')
    anchor = BlockMeanCamera(16).project_smooth(raw, decode(restore(raw, detail)))
    rows = list(pool(raw, anchor, infer))
    chosen, _, _ = select(rows, infer)
    return anchor, [(i, rows[i][1]) for i in chosen if i != 0]


def screen_pool(raw, records, infer):
    """Evaluate the same deformations with the screen model, without area projection."""
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check
    from portrait_texture_alignment import descriptors

    _check(raw)
    rows = list(records)
    if not rows:
        raise ValueError('Need a primary screen candidate')
    primary = rows[0][1]
    obs = glare.degrid(raw)
    points = geometry.locate(primary, infer)
    strength = float(descriptors(primary)[4].std())
    ids = list(range(len(rows)))
    states = [geometry.measurements(geometry.locate(p, infer))/SCALES for _, p, _, _ in rows]
    for pic, (spread, rise) in proposals(primary, points):
        score, replay = glare.score(obs, pic)
        label = 'corners'+('+' if spread > 0 else '-')+('+' if rise > 0 else '-')
        rows.append((label, pic, score, replay))
        state = geometry.measurements(geometry.locate(pic, infer))/SCALES
        if (glare.plausible(score) and score['mean'] >= rows[0][2]['mean']-.035
                and .88*strength <= descriptors(pic)[4].std() <= 1.12*strength
                and all(distinct(state, other) for other in states)):
            ids.append(len(rows)-1)
            states.append(state)
    return rows, ids


def screen_predict(raw, velocity, detail, decode, infer):
    import portrait_aperture_guides as guide

    current = guide.screen_predict(raw, velocity, detail, decode, infer)
    rows, ids = screen_pool(raw, current, infer)
    return [rows[j] for j in ids]
