"""Project a registered generated face's gradients onto supported spatial scales."""
import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
from portrait_screen_hypotheses import _bytes, _check, blur


def texture_ratio(photo):
    """Estimate the strength of fine detail relative to wider facial contours."""
    fine, coarse = (shared.band(photo, s)[180:399, 134:376].std()
                    for s in ((.65, 2.2), (2.5, 10.)))
    return float(fine)/max(float(coarse), .5)


def _gradient(x):
    return (np.diff(x, axis=0, append=x[-1:, :]), np.diff(x, axis=1, append=x[:, -1:]))


def _adjoint(grad, axis):
    # The terminal forward difference on each scan line is zero.
    return np.roll(grad, 1, axis)-grad


def _solve(dy, dx, radius):
    """DCT solution with reflecting boundaries and suppression of low frequencies."""
    rhs = _adjoint(dx, 1)+_adjoint(dy, 0)
    lam = 2.-2.*np.cos(np.arange(512, dtype=np.float32)*(np.pi/512.))
    spectrum = lam[:, None]+lam[None, :]
    return cv2.idct(cv2.dct(rhs)*spectrum/(spectrum**2+radius**-4))


def project(photo, prior, *, strong):
    _check(photo)
    _check(prior)
    z = shared.luminance(shared.register(photo, prior))
    y = shared.luminance(photo)
    a, b = [blur(k, 2.6)-blur(k, 11.) for k in (y, z)]
    aa, ab, bb = [blur(k, 8.) for k in (a*a, a*b, b*b)]
    agreement = np.clip(ab/np.sqrt((aa+3.)*(bb+3.)), 0., 1.)
    gain = np.clip(np.sqrt((aa+12.)/(bb+12.)), .48, 1.25)
    weight = np.clip((agreement-.20)/.58, 0., 1.)
    fy, fx = np.indices(y.shape, dtype=np.float32)
    mask = np.clip((1.75-np.hypot((fx-256)/125., (fy-293)/135.))/.50, 0., 1.)
    dy, dx = _gradient(y)
    sy, sx = _gradient(z)
    radius, strength = (2., .95) if strong else (1.1, .78)
    w = mask*strength*(.16+.84*weight)
    if strong:
        # Broader changes require agreement on local edge direction, too.
        lo = blur(y, 1.55)
        vx, vy = _gradient(lo)
        ux, uy = _gradient(blur(z, 1.55))
        aa, ab, bb = [blur(k, 3.5) for k in (vx*vx+vy*vy, vx*ux+vy*uy, ux*ux+uy*uy)]
        trust = np.clip(ab/np.sqrt((aa+.8)*(bb+.8)), 0., 1.)
        w *= .22+.78*trust
        dx = .65*dx
        dy = .65*dy
    delta = _solve(w*(gain*sy-dy), w*(gain*sx-dx), radius)
    if strong:
        delta += .22*mask*weight*(lo-blur(lo, 3.1))
    return _bytes(photo.astype(np.float32)+delta[..., None])


def _energy(photo):
    return float(shared.band(photo, (.65, 2.2))[180:399, 134:376].std())


def _updated(raw, photo, prior, record, strong, energy):
    proposed = project(photo, prior, strong=strong)
    local = anchor.measurements(photo, {0: proposed})[0]
    if (local['min'] < .98 or local['mid'] < .97 or local['correlation'] < .98
            or local['noise'] > .55*local['pre_detail']
            or not 1.05*energy <= local['pre_detail'] <= 2.*energy):
        return None
    fresh = anchor.measurements(raw, {0: proposed})[0]
    if (fresh['correlation'] < record['correlation']-.02 or fresh['min'] < record['min']-.02
            or fresh['mid'] < record['mid']-.03):
        return None
    if 'shifts' in record:
        scores = detail.displaced_similarity(raw, proposed, record['shifts'])
        if min(scores.values()) < .70 or np.mean(list(scores.values())) < .82:
            return None
        fresh['projected_regions'] = scores
    return proposed, dict(record, **fresh, projection='edge' if strong else 'fine',
                          guide=photo, guide_match=local['correlation'])


def revise(raw, rows, infer):
    """Refine in place in the ranking, never count a sharper copy as another candidate."""
    _check(raw)
    result = list(rows)
    if not result:
        return result
    strong = np.mean([texture_ratio(p) for _, p, _ in rows]) < .25
    for index, (i, photo, record) in enumerate(rows):
        energy = _energy(photo)
        if energy >= 1.6:
            continue
        update = _updated(raw, photo, infer(photo), record, strong, energy)
        if update is None:
            continue
        proposed, measurements = update
        if all(detail.different(q, proposed) and detail.different(proposed, q)
               for k, (_, q, _) in enumerate(result) if k != index):
            result[index] = i, proposed, measurements
    return result


def enhance(raw, rows, model, devices, *, cpu=False):
    """Optional GFPGAN pass on soft motion estimates only. Fall back as a set."""
    import portrait_generator_shapes as generator
    import portrait_style_feedback as style
    from portrait_shutter_recovery import prepare

    if not any(_energy(photo) < 1.6 for _, photo, _ in rows):
        return rows, devices
    neutral = generator.grid((), (0., 0., 0.))

    def process(device):
        encode, decode, hardware = style.split_runner(model, device, transform=generator.steer)

        def infer(photo):
            return decode((*encode(prepare(photo)), neutral))

        return revise(raw, rows, infer), [devices, hardware]

    if not cpu:
        try:
            return process('GPU')
        except RuntimeError:
            pass
    return process('CPU')
