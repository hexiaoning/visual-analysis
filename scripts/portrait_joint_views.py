"""Independent decodes of one observation with residual shape uncertainty."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
import portrait_shape_statistics as geometry
from portrait_shape_atlas import SCALES


def drafts(raw, detail, decode):
    from portrait_detail_branches import restore

    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError("Expected one 32px area observation")
    guide = restore(raw, detail)
    yield decode(guide)
    yield cv2.flip(decode(restore(cv2.flip(raw, 1), detail)), 1)
    # A third decoding lattice changes both the scale and the sampling phase.
    transform = cv2.getRotationMatrix2D((255.5, 272.), -2.5, 1.09)
    transform[:, 2] += [4.5, -3.5]

    def warp(image, affine):
        return cv2.warpAffine(image, affine, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
    yield warp(decode(warp(guide, transform)), cv2.invertAffineTransform(transform))


def views(raw, detail, decode):
    camera = BlockMeanCamera(16)
    for draft in drafts(raw, detail, decode):
        if not isinstance(draft, np.ndarray) or draft.dtype != np.uint8 or draft.shape != (512, 512, 3):
            raise ValueError('Expected a 512px BGR8 decoder output')
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        image = camera.project_smooth(raw, draft)
        if not camera.contains(raw, image):
            raise ArithmeticError('Inexact view projection')
        yield image, cost


def fit(predicted, original, requested, observed):
    """Estimate a distribution of real errors and a regularized inverse warp response.

    Shapes, requested motions and measured changes are all normalized by SCALES.
    Only aggregate statistics are retained.
    """
    x, y, u, v = [np.asarray(data, float) for data in (predicted, original, requested, observed)]
    if (x.ndim != 2 or x.shape[1] != 6 or x.shape != y.shape or len(x) < 24
            or u.ndim != 2 or u.shape[1] != 6 or u.shape != v.shape or len(u) < 24
            or not all(np.isfinite(a).all() for a in (x, y, u, v))):
        raise ValueError('Need matched calibration and response samples')
    center = x.mean(0)
    std = np.maximum(x.std(0), .75)
    design = np.clip((x-center)/std, -2.5, 2.5)
    offset = design.mean(0)
    design -= offset
    residual = np.clip(y-x, -2., 2.)
    bias = residual.mean(0)
    beta = np.linalg.solve(design.T@design+.8*len(x)*np.eye(6), design.T@(residual-bias))
    cov = np.cov((residual-bias-design@beta).T)
    cov = .78*cov+.22*np.diag(np.diag(cov))+.0025*np.eye(6)
    # Solve for a forward response pulled toward half the commanded motion.
    reg = .04*len(u)*np.eye(6)
    forward = np.linalg.solve(u.T@u+reg, u.T@v+.5*reg)
    inverse = forward.T@np.linalg.inv(forward@forward.T+.045*np.eye(6))
    return {k: z.tolist() for k, z in dict(center=center, std=std, beta=beta,
                                            bias=bias-offset@beta, cov=cov, inverse=inverse).items()}


def support(state, model):
    """Stratify the residual ellipsoid into a center, axis ends and mixed corners."""
    from itertools import product

    center, std, beta, bias, cov, inv = [np.asarray(model[k], float)
                                        for k in ('center', 'std', 'beta', 'bias', 'cov', 'inverse')]
    if (np.shape(state) != (6,) or any(x.shape != (6,) for x in (center, std, bias))
            or any(x.shape != (6, 6) for x in (beta, cov, inv))
            or not all(np.isfinite(x).all() for x in (state, center, std, bias, beta, cov, inv))
            or std.min() <= 0 or not np.allclose(cov, cov.T)):
        raise ValueError('Invalid view calibration')
    val, axes = np.linalg.eigh(cov)
    if val.min() <= 0:
        raise ValueError('Covariance must be positive definite')
    # Symmetric square root avoids dependence on eigenvector order and sign.
    root = (axes*np.sqrt(val))@axes.T
    signs = np.array(list(product([-1., 1.], repeat=6)))
    basis = np.eye(6)*1.9
    offsets = np.concatenate([np.zeros((1, 6)), basis, -basis, .88*signs])
    prediction = state+bias+np.clip((state-center)/std, -2.5, 2.5)@beta
    targets = prediction+offsets@root
    targets[:, [0, 4]] = np.maximum(targets[:, [0, 4]], 0.)
    return targets


def _distance(points, targets):
    return np.sqrt(np.mean((points[:, None]-targets[None])**2, axis=-1))


def _loss(gaps):
    # Preserve typical shapes, but penalize missing an entire region.
    return .35*gaps.mean(axis=-1)+.40*np.sort(gaps, axis=-1)[..., -12:].mean(axis=-1)+.25*gaps.max(axis=-1)


def plan(states, model, count=7):
    """Choose residual directions against decoded views, not against each other."""
    states = np.asarray(states, float)
    targets = support(states[0], model)
    inverse = np.asarray(model['inverse'])
    covered = _distance(states, targets).min(0)
    distance = _distance(targets, targets)
    uses = np.zeros(len(states))
    chosen = []
    for j in range(count):
        gaps = np.minimum(covered, distance)
        loss = _loss(gaps)
        loss[chosen] = np.inf
        ix = 0 if j == 0 else int(loss.argmin())
        chosen.append(ix)
        covered = gaps[ix]
        requests = (targets[ix]-states)@inverse
        # Prefer a nearby decoder but spread the trials across distinct textures.
        best = int((np.mean(requests**2, axis=1)+.22*uses).argmin())
        uses[best] += 1.
        yield best, ix, requests[best]*SCALES


def render(images, points, model, *, protected=False):
    import portrait_brow_profiles as brows
    import portrait_shape_atlas as atlas

    states = np.stack([geometry.measurements(p) for p in points])
    bases = [brows._protect(p, atlas._basis(p, state)) for p, state in zip(points, states)]
    for src, target, request in plan(states/SCALES, model):
        state = states[src]
        limit = np.array([min(6., max(state[0], 0.)*.48), 9., 10., 15.,
                          min(11., max(state[4], 0.)*.48), 9.])
        if protected:
            limit[:3] = 0.
        change = np.clip(request, -limit, limit)
        for factor in (1., .8, .6, .4, .2):
            draft = atlas._warp(images[src], bases[src], change*factor)
            if draft is not None:
                yield src, target, change*factor, draft
                break
        else:
            raise ValueError('Failed to bound local deformation')


def expand(raw, decoded, model, infer):
    from portrait_lip_corners import _project

    camera = BlockMeanCamera(16)
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3)
            or len(decoded) != 3 or not all(camera.contains(raw, p) and np.isfinite(c) and c >= 0
                                            for p, c in decoded)):
        raise ValueError('Need three aligned views consistent with one observation')
    images = [p for p, _ in decoded]
    points = [geometry.locate(p, infer) for p in images]
    for j, pic in enumerate(images):
        yield pic, j, -1, 0., np.zeros(6)
    for src, target, change, draft in render(images, points, model):
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        out = _project(raw, images[src], draft)
        if not camera.contains(raw, out):
            raise ArithmeticError('Inexact replay')
        yield out, src, target, cost, change


def extremes(images, points, protected=False):
    """Stress the joint tail: wide eyes with low corners and its reverse."""
    import portrait_brow_profiles as brows
    import portrait_shape_atlas as atlas
    from portrait_lip_corners import _flow, _transport

    for i, sign in enumerate((1., -1.)):
        src = (1-i) % len(images)
        p, im = points[src], images[src]
        state = geometry.measurements(p)
        basis = brows._protect(p, atlas._basis(p, state))
        change = sign*np.array([min(5., .43*max(0., state[0])), 4., -1.5, 0., 0., 0.])
        if protected:
            change[:] = 0
        for factor in (1., .75, .5, .25):
            draft = atlas._warp(im, basis, change*factor)
            if draft is not None:
                break
        else:
            raise ValueError('Failed to bound eye motion')
        draft, actual = _transport(draft, _flow(p), 0., -9.*sign)
        step = change*factor
        step[5] = actual[1]
        yield src, 77+i, step, draft


def supplement(raw, decoded, infer):
    from portrait_lip_corners import _project

    camera = BlockMeanCamera(16)
    images = [p for p, _ in decoded]
    points = [geometry.locate(p, infer) for p in images]
    for src, target, step, draft in extremes(images, points):
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        out = _project(raw, images[src], draft)
        if not camera.contains(raw, out):
            raise ArithmeticError('Inexact replay')
        yield out, src, target, cost, step


def separated(a, b):
    delta = np.abs(a-b)
    return delta.max() >= .92 or np.count_nonzero(delta >= .50) >= 2


def choose(states, eligible, model, *, mandatory=(0,), budget=5):
    """Cover hypothesized originals including both tails, using measured final shapes."""
    from itertools import combinations

    states = np.asarray(states, float)
    n = len(states)
    if (not 1 <= n <= 16 or states.shape != (n, 6) or not np.isfinite(states).all()
            or not mandatory or mandatory[0] != 0 or len(set(mandatory)) != len(mandatory)
            or not len(mandatory) <= budget <= 6 or len(set(eligible)) != len(eligible)
            or not set(mandatory) <= set(eligible) <= set(range(n))):
        raise ValueError('Invalid panel')
    targets = support(states[0], model)
    tails = targets[0]+np.array([1., -1.])[:, None]*[1.25, .65, -.25, 0., 0., -1.5]
    distance = _distance(states, targets)
    end = _distance(states, tails)
    valid = [j for j in eligible if j not in mandatory
             and all(separated(states[i], states[j]) for i in mandatory)]
    # Protect isolated feasible shapes that the fitted covariance underweights.
    # If one end of the range has no neighbor, dropping it is irreversible.
    empirical = _distance(states, states[list(eligible)])
    best = None
    for size in range(min(budget-len(mandatory), len(valid))+1):
        for group in combinations(valid, size):
            if not all(separated(states[i], states[j]) for i, j in combinations(group, 2)):
                continue
            ids = list(mandatory+group)
            error = _loss(distance[ids].min(axis=0))+.18*end[ids].min(axis=0).mean()
            radius = empirical[ids].min(axis=0).max()
            key = float(error+.45*radius)+.0015*size, size, tuple(ids)
            if best is None or key < best:
                best = key
    return best[-1]


def select(rows, decoder_costs, model, infer, budget=5):
    from portrait_texture_alignment import descriptors

    states = np.stack([geometry.measurements(geometry.locate(p, infer))/SCALES for p, *_ in rows])
    levels = [float(descriptors(p)[4].std()) for p, *_ in rows]
    allowed = [0]
    for j, (_, src, _, cost, _) in enumerate(rows):
        if not j or not 0. <= cost <= 3.:
            continue
        # The third decoder can miss exterior pixels beyond the rotated crop.
        if (decoder_costs[src] <= max(10., 2.4*decoder_costs[0])
                and 0. < .80*levels[0] <= levels[j] <= 1.25*levels[0]):
            allowed.append(j)
    return choose(states, allowed, model, budget=budget), states, levels, allowed


def predict(raw, detail, decode, model, infer, budget=5):
    """Only raw contains image-specific evidence. All other inputs are fixed models."""
    decoded = list(views(raw, detail, decode))
    pool = list(expand(raw, decoded, model, infer))
    pool.extend(supplement(raw, decoded, infer))
    ids, _, _, _ = select(pool, [c for _, c in decoded], model, infer, budget)
    return [(j, pool[j][0]) for j in ids]


def screen_pool(raw, records, model, infer, *, additional=()):
    """Evaluate joint changes on a screen capture with its separate glare model."""
    import portrait_glare_hypotheses as glare
    from portrait_aperture_guides import bridge_edge
    from portrait_screen_hypotheses import _check
    from portrait_texture_alignment import descriptors

    _check(raw)
    rows = list(records)
    if not 1 <= len(rows) <= 5:
        raise ValueError('Need one to five earlier screen candidates')
    obs = glare.degrid(raw)
    primary = rows[0][1]
    points = [geometry.locate(primary, infer)]
    protect = bridge_edge(primary, points[0])
    mandatory = tuple(range(len(rows)))
    allowed = list(mandatory)
    level = float(descriptors(primary)[4].std())
    variants = list(render([primary], points, model, protected=protect))
    variants.extend(extremes([primary], points, protected=protect))
    for index, (_, _, _, image) in enumerate(variants, 1):
        if protect:
            # A connected edge across the bridge may be a glasses frame.
            _, _, down, _ = geometry.frame(points[0])
            y, x = np.indices(image.shape[:2])
            fixed = (x-points[0][54, 0])*down[0]+(y-points[0][54, 1])*down[1] <= 0.
            image[fixed] = primary[fixed]
        info, replay = glare.score(obs, image)
        rows.append((f'joint{index}', image, info, replay))
        if (glare.plausible(info) and info['mean'] >= rows[0][2]['mean']-.035
                and .85*level <= descriptors(image)[4].std() <= 1.18*level):
            allowed.append(len(rows)-1)
    for name, pic in additional:
        info, replay = glare.score(obs, pic)
        rows.append((name, pic, info, replay))
        if (glare.plausible(info) and info['mean'] >= rows[0][2]['mean']-.035
                and .78*level <= descriptors(pic)[4].std() <= 1.32*level):
            allowed.append(len(rows)-1)
    states = np.stack([geometry.measurements(geometry.locate(p, infer))/SCALES for _, p, _, _ in rows])
    ids = choose(states, allowed, model, mandatory=mandatory, budget=min(5, len(mandatory)+2))
    # A landmark difference alone can be nearly invisible in a screen photograph.
    # Check registered texture and stable opening at two landmark scales as well.
    keep = list(mandatory)
    for j in list(ids)+[k for k in allowed if k not in ids]:
        if j in mandatory or len(keep) >= min(len(mandatory)+2, 5):
            continue
        if all(separated(states[j], states[i]) and glare.distinct(rows[i][1], rows[j][1], infer)
               for i in keep):
            keep.append(j)
    return rows, tuple(keep), protect


def screen_views(raw, detail, decode):
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check

    _check(raw)
    obs = glare.degrid(raw)
    red = dict(glare.diffuse_guides(obs))
    base = red.get('matte')
    if base is None:
        base = dict(glare.guides(obs))['diffuse']
    x = BlockMeanCamera(16).forward(base)
    for j, pic in enumerate(drafts(x, detail, decode)):
        yield f'view{j}', glare.decorate(obs, pic)


def screen_predict(raw, velocity, detail, decode, model, infer):
    import portrait_haar_flow as haar

    current = haar.screen_predict(raw, velocity, detail, decode, infer)
    if not current or len(current) >= 5:
        return current
    rows, ids, _ = screen_pool(raw, current, model, infer, additional=screen_views(raw, detail, decode))
    return [rows[j] for j in ids]
