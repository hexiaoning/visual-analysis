"""Single-view optical layer hypotheses. Guides are never returned as output."""
import ctypes
from pathlib import Path

import cv2
import numpy as np

import portrait_rim_features as rim
from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import frame

CAMERA = BlockMeanCamera(16)
NAMES = ('lower-wire', 'full-rim', 'suppress-glare')
LENSES = ((49., 30., 19., 13., 2.3, 4.), (55., 37., 4., 11., 4.0, 4.))


class Optics:
    def __init__(self, path):
        if not Path(path).is_absolute():
            raise ValueError('Absolute DLL path required')
        self.lib = ctypes.CDLL(str(Path(path).resolve(strict=True)))
        self.draw = self.lib.optical_planes
        src = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        dst = np.ctypeslib.ndpointer(np.float32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        self.draw.argtypes = [src, src, dst]
        self.draw.restype = ctypes.c_int

    def planes(self, eyes, lens):
        xy = np.require(eyes, dtype=np.float64, requirements=['C', 'A'])
        params = np.require(lens, dtype=np.float64, requirements=['C', 'A'])
        if xy.shape != (2, 2) or params.shape != (6,):
            raise ValueError('Invalid eye centers or lens parameters')
        result = np.empty((512, 512, 3), 'f')
        if self.draw(xy, params, result):
            raise ValueError('Unsupported lens or pose')
        return result


def _blur(pic, sigma):
    return cv2.GaussianBlur(pic, (0, 0), sigma)


def _taper(eyes):
    u = eyes[1]-eyes[0]
    v = np.array([-u[1], u[0]])
    y, x = np.indices((512, 512), 'f')
    local = np.stack((x, y), 2)-eyes.mean(0)
    a, b = ((local@axis)*128./(u@u) for axis in (u, v))
    # Retain the face outside the optical region exactly.
    w = np.clip(np.minimum((176.-abs(a))/38., (88.-abs(b-5.))/34.), 0., 1.)
    return np.float32((w*w*(3.-2.*w))[..., None])


def guides(guide, points, optics):
    if guide.shape != (512, 512, 3) or guide.dtype != np.uint8:
        raise ValueError('Expected an aligned guide')
    eyes, _, _, _ = frame(points)
    a = guide.astype('f')
    for index, params in enumerate(LENSES):
        parts = optics.planes(eyes, params)
        dark, tint, light = [parts[:, :, j:j+1] for j in range(3)]
        # A faint tint plus opposing highlights distinguish wire from plastic.
        opacity = dark*(.61 if not index else .72)
        base = a*(1.-.04*tint)
        painted = base*(1.-opacity)+opacity*np.float32([27., 24., 23.])
        painted += (225.-painted)*light*(.71 if not index else .21)
        yield np.clip(np.rint(_blur(painted, .82)), 0, 255).astype('u1')

    # Estimate a second guide by reducing isolated highlights and left/right
    # exposure asymmetry. Keep measured low frequencies for final projection.
    center = eyes.mean(0)
    axis = eyes[1]-eyes[0]
    matrix = np.eye(2)-2.*np.outer(axis, axis)/(axis@axis)
    mirror = cv2.warpAffine(a, np.column_stack([matrix, center-matrix@center]),
                            (512, 512), borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    other = cv2.cvtColor(mirror, cv2.COLOR_BGR2GRAY)
    strength = np.maximum(gray-other-14., gray-_blur(gray, 20.)-10.)
    spot = _blur(np.clip(strength/40., 0., 1.), 5.)[..., None]
    alt = a+(mirror-a)*(.16+.78*spot)
    alt = .75*alt+.25*_blur(alt, 8.)
    out = a+_taper(eyes)*(alt-a)
    yield np.clip(np.rint(out), 0, 255).astype('u1')


def proposals(raw, parent, points, upsample, decode, optics):
    import portrait_detail_branches as detail

    if (raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not CAMERA.contains(raw, parent)):
        raise ValueError('Expected one matching 32px observation')
    guide = detail.restore(raw, upsample)
    eyes, _, _, _ = frame(points)
    weight = _taper(eyes)
    for prepared in guides(guide, points, optics):
        decoded = decode(prepared)
        if decoded.shape != parent.shape or decoded.dtype != np.uint8:
            raise ValueError('Unexpected image decoder output')
        mix = parent+weight*(decoded.astype('f')-parent)
        draft = np.clip(np.rint(mix), 0, 255).astype('u1')
        result = CAMERA.project_smooth(raw, draft, preserve=weight[..., 0] == 0., feather=12.)
        if not CAMERA.contains(raw, result):
            raise ArithmeticError('Optical projection failed')
        yield result


def edge_energy(a, b):
    # Suppress changes in exposure and skin tone. Include both eye areas.
    def patch(pic):
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        return (_blur(y, 1.)-_blur(y, 5.))[183:309, 128:384]
    diff = patch(a)-patch(b)
    return [float(np.sqrt((p*p).mean())) for p in np.hsplit(diff, 2)]


def distinct(x, y, a, b, threshold):
    """Require a class crossing and spatial contrast on both sides."""
    if not np.isfinite([a, b, threshold]).all():
        raise ValueError('Invalid evidence')
    if (a >= threshold) == (b >= threshold) or abs(a-b) < .16:
        return False
    energy = edge_energy(x, y)
    return min(energy) >= 3.8 and sum(energy) >= 11.


def select(raw, base, proposals, heads):
    from portrait_local_eigenmodes import assess
    from portrait_texture_alignment import descriptors
    if (not base or len(proposals) != 3 or raw.shape != (32, 32, 3)
            or not all(CAMERA.contains(raw, q) for q in [*base, *proposals])):
        raise ValueError('Missing or inconsistent optical candidates')
    high = heads['high']
    cutoff = float(high['threshold'])
    low = rim.score(raw, heads['low'])
    if not np.isfinite(cutoff):
        raise ValueError('Nonfinite classification threshold')
    base_scores = [rim.score(p, high) for p in base]
    originals = float(descriptors(base[0])[4].std())
    trials = []
    for i, pic in enumerate(proposals):
        score = rim.score(pic, high)
        stress, clipping = assess(base[0], pic)
        ratio = float(descriptors(pic)[4].std()/max(originals, 1.e-6))
        quality = bool(stress <= 4.5 and clipping <= .02 and .75 <= ratio <= 1.30)
        change = all(distinct(p, pic, prev, score, cutoff) for p, prev in zip(base, base_scores))
        # An ambiguous stem can support two optical explanations. Never
        # imply that the mere existence of a sharp rendering establishes one.
        consistent = (.04 <= low <= .85 and (score >= cutoff) == (i != 2))
        trials.append(dict(score=score, delta=min(abs(score-v) for v in base_scores),
                           strength=ratio, stress=float(stress), clipping=float(clipping),
                           quality=quality, changed=change, consistent=consistent))
    eligible = [j for j, v in enumerate(trials) if v['quality'] and v['consistent'] and v['changed']]
    selected = max(eligible, key=lambda i: trials[i]['delta'], default=None)
    return dict(prior=base_scores, input=low, trials=trials, selected=selected)


def predict(raw, upsample, decode, fit, infer, cover, aperture, flow, residuals, optics, heads):
    """Extend the selected set. No per-photo labels or references are consumed."""
    import portrait_joint_envelopes as joint
    result, record = joint.predict(raw, upsample, decode, fit, infer, cover,
                                   aperture, flow, residuals)
    score = rim.score(raw, heads['low'])
    if not .04 <= score <= .85:
        return result, dict(baseline=record, input=score, selected=None)
    base = [p for _, p in result]
    points = np.float32(record['points'][record['ids'][0]])
    extra = list(proposals(raw, base[0], points, upsample, decode, optics))
    info = select(raw, base, extra, heads)
    if info['selected'] is not None:
        i = info['selected']
        result = [*result, (NAMES[i], extra[i])]
    return result, dict(baseline=record, **info)
