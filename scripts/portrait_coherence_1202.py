"""Single-image motion branch with a pre-inference screen-pattern veto."""
import cv2
import numpy as np


def motion_support(raw):
    from portrait_display_probes_1115 import periodicity
    from portrait_relative_sweep_1201 import fit

    scores, _ = fit(raw)
    mean = scores.mean(0)
    index = np.unravel_index(mean.argmax(), mean.shape)
    local = scores[:, index[0], index[1]]
    peaks = periodicity(raw)
    # A display lattice can mimic a long sweep even across all four regions.
    use = peaks <= .05 and mean[index] >= 75 and local.min() >= 40
    return dict(use=bool(use), periodicity=peaks, strength=float(mean[index]),
                local=local.tolist())


def directional(y, axis, sigma):
    axis = np.array(axis, dtype='f', copy=True)
    if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1.e-5:
        raise ValueError('expected a nonzero motion direction')
    axis /= np.linalg.norm(axis)
    n = 2*int(np.ceil(sigma*3))+1
    u, v = np.meshgrid(np.arange(n)-n//2, np.arange(n)-n//2)
    along = u*axis[0]+v*axis[1]
    across = u*axis[1]-v*axis[0]
    w = np.exp(-.5*(along/sigma)**2)*np.maximum(0., 1.-abs(across))
    return cv2.filter2D(y, -1, (w/w.sum()).astype('f'))


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def gray(x):
    return cv2.cvtColor(x.astype('f'), cv2.COLOR_BGR2GRAY)


def byte(x):
    return np.clip(np.rint(x), 0, 255).astype('u1')


def refine(raw, pair, axis, decoded):
    """Damp unsupported outer contours, preserving relative changes in the face."""
    if (raw.shape != (512, 512, 3) or pair.shape != (2, *raw.shape)
            or decoded.shape != pair.shape or any(x.dtype != np.uint8 for x in (raw, pair, decoded))):
        raise ValueError('expected aligned BGR8 frame and two view pairs')
    normal = [axis[1], -axis[0]]
    y, x = np.indices(raw.shape[:2], dtype='f')
    center = np.exp(-(((x-256)/146)**6+((y-298)/120)**6))
    obs = gray(raw)
    a, b = map(gray, pair)
    shared = (a+b)*.5

    def coherence(u, v):
        p, q = (blur(t, 1.)-blur(t, 4.) for t in (u, v))
        return 2*blur(p*q, 5.)/(blur(p*p+q*q, 5.)+1.)

    agreement = coherence(a, b)
    result = []
    for frame, v, prior in zip(pair, (a, b), decoded):
        trust = np.clip(.7*coherence(v, obs)+.3*agreement, 0, 1)
        p = blur(v, 1.)
        along = p-directional(p, axis, 4.)
        across = p-directional(p, normal, 3.)
        change = blur(v-shared, 1.5)-blur(v-shared, 6.)
        correction = .4*(v-blur(v, .9))-(.45*along+.2*across)+.4*change
        correction = center*correction+(1-center)*(.8*(obs-v)*(1-trust))
        base = byte(frame+correction[..., None])
        residual = gray(base)-gray(prior)
        low, broad, thin = (blur(residual, s) for s in (5., 20., 1.3))
        detail = .15*(broad-low)+.15*(low-thin)+.3*(thin-residual)
        result.append(byte(base+detail[..., None]))
    return np.stack(result)


def generate(raw, decode, assess, support, alignment, *, calibration=None):
    """Decode one input. Only try a motion pair on supported observations."""
    from portrait_relative_sweep_1201 import propose, accepted

    evidence = motion_support(raw)
    if evidence['use']:
        pair, axis, _ = propose(raw)
        bank = refine(raw, pair, axis, np.stack([decode(x) for x in pair]))
        report = assess(raw, bank)
        ids = accepted(report, support, alignment)
        if len(ids) == 2:
            return bank, dict(evidence=evidence, branch='motion', picks=ids, report=report)
    return fallback(raw, decode(raw), evidence, assess, support, alignment, calibration)


def fallback(raw, direct, evidence, assess, support, alignment, calibration):
    """Use after the motion pair fails or has insufficient input evidence."""
    from portrait_relative_sweep_1201 import accepted

    bank = direct[None]
    if calibration is not None and evidence['periodicity'] <= .08:
        from portrait_display_probes_1115 import clarity
        from portrait_edge_spread_1200 import conservative, proposals
        if clarity(raw, calibration) >= 0:
            pool = proposals(raw, bank[0])
            bank, report, ids = conservative(raw, pool, support, alignment, assess, calibration)
            return bank, dict(evidence=evidence, branch='protected', picks=ids, report=report)
        if evidence['periodicity'] <= .05:
            # Evaluate the mild result itself before discarding observable contours.
            mild = proposals(raw, bank[0])[:1]
            report = assess(raw, mild)
            ids = accepted(report, support, alignment)
            row = report['rows'][0]
            if ids and min(row['feature'], row['match']) >= .98:
                return mild, dict(evidence=evidence, branch='mild', picks=ids, report=report)
    report = assess(raw, bank)
    ids = accepted(report, support, alignment)
    return bank, dict(evidence=evidence, branch='direct', picks=ids, report=report)