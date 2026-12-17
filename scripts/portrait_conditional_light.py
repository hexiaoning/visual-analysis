"""Offline single-image experiment with a shared, spatially varying light field.

Training estimates only first and second moments. The decoder and landmark
model are supplied by the caller. A fitted 64px replay checks arithmetic, not
whether the assumed illumination or the generated features are true.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_opening as opening
import portrait_shared_appearance as shared
import portrait_sharp_appearance as sharp
import portrait_tone_hypotheses as tone
from portrait_preimage import BlockMeanCamera

ROI = np.s_[19:53, 13:51]
SIZE = 34*38


def _validate(pic, side):
    if not isinstance(pic, np.ndarray) or pic.shape != (side, side, 3) or pic.dtype != np.uint8:
        raise ValueError(f"Expected {side}px BGR8")


def fit(photos):
    """Fit normalized portrait statistics on aligned training photos only."""
    rows = []
    for pic in photos:
        _validate(pic, 512)
        thumb = cv2.resize(pic, (64, 64), interpolation=cv2.INTER_AREA)
        for image in (thumb, thumb[:, ::-1]):
            y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
            patch = y[24:50, 18:46]
            z = np.clip((y-patch.mean())/max(16., patch.std()), -3.5, 3.5)
            rows.append(z[ROI].ravel())
    if len(rows) < 4:
        raise ValueError("Need at least two aligned training portraits")
    a = np.asarray(rows, dtype=np.float64)
    mean = a.mean(0)
    centered = a-mean
    return mean.astype('f'), ((centered.T@centered)/len(a)).astype('f')


def scene(raw, mean, cov):
    """Condition a Gaussian prior on a noisy, partially shaded 64px observation."""
    _validate(raw, 64)
    if (mean.shape != (SIZE,) or cov.shape != (SIZE, SIZE) or
            not np.isfinite(mean).all() or not np.isfinite(cov).all()):
        raise ValueError("Invalid spatial moments")
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    # The smaller test-time window excludes bright borders and dark headwear.
    patch = y[26:48, 21:43]
    z = np.clip((y-patch.mean())/max(12., patch.std()), -3.5, 3.5)
    v = z[ROI].ravel()
    yy, xx = np.mgrid[19:53, 13:51].astype('f')+.5

    def gauss(x, y, s, t):
        return np.exp(-.5*(((xx-x)/s)**2+((yy-y)/t)**2))

    eyes = gauss(24, 30, 4, 2.2)+gauss(40, 30, 4, 2.2)
    lips = gauss(32, 46.5, 5, 2)
    mask = np.clip((1.12-np.hypot((xx-32)/17, (yy-36.6)/16))/.27, 0, 1)
    delta = (xx.ravel()[:, None]-xx.ravel())**2+1.7*(yy.ravel()[:, None]-yy.ravel())**2
    noise = .35*np.exp(-delta/55)+.19*np.exp(-delta/6)
    noise.flat[::len(v)+1] += (.22+.62*eyes+.32*lips).ravel()**2
    eye = gauss(24, 30, 2.7, .88)+gauss(40, 30, 2.7, .88)
    mouth = gauss(32, 46.5, 3.9, .85)

    def feature(f):
        return (f-cv2.GaussianBlur(f, (0, 0), 1.8)).ravel()

    # Compute only two columns of the posterior covariance operator.
    h = np.stack([feature(eye), feature(mouth)], axis=1)
    gain = cov@h
    solution = np.linalg.solve(cov+noise, np.column_stack((v-mean, gain)))
    center = mean+cov@solution[:, 0]
    response = gain-cov@solution[:, 1:]
    variance = (h*response).sum(0)
    if not np.isfinite(solution).all() or np.any(variance < -1e-5):
        raise ValueError("Invalid conditional covariance")
    move = response/np.sqrt(np.maximum(variance, 1e-8))
    base = np.clip(136+36*z, 10, 238)
    chroma = raw.astype('f')-y[:, :, None]
    offset = np.array([-20, -1, 17], dtype='f')
    # Deliberately probe both tails. These coefficients do not assign probabilities.
    for key, dp in [('mean', 0.), ('dark', -2.9*move[:, 0]-3.3*move[:, 1]),
                    ('light', 2.9*move[:, 0]+2.3*move[:, 1])]:
        gray = base.copy()
        gray[ROI] += mask*(145+34*(center+dp).reshape(yy.shape)-base[ROI])
        yield key, quant(gray[:, :, None]+.28*chroma+offset*.76)


def quant(a):
    return np.uint8(np.rint(np.clip(a, 0, 255)))


def field(raw, neutral):
    """Estimate broad illumination and colour offsets before any decoding."""
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    dst = cv2.cvtColor(neutral, cv2.COLOR_BGR2GRAY)
    delta = dst.astype('f')-gray
    low = cv2.GaussianBlur(delta, (0, 0), .98)
    tint = (neutral.astype('f')-raw)-delta[..., None]
    smooth = cv2.GaussianBlur(tint, (0, 0), .65)
    corrected = raw+.86*low[:, :, None]+.88*smooth
    return quant(corrected).astype('i')-raw


def put(raw, shift, draft):
    _validate(draft, 512)
    grid = BlockMeanCamera(8)
    target = quant(raw.astype('i')+shift)
    out = grid.project_smooth(target, draft)
    if not np.array_equal(grid.forward(out).astype('i')-shift, raw):
        raise ArithmeticError('Inexact replay')
    display = cv2.resize(shift.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    return out, quant(out-display)


def choose(names, metrics, pair, shadow=False):
    """Take one supported portrait. Only keep an independently distinct second."""
    eligible = [key for key in names if metrics[key]['eligible'] and metrics[key]['rawcorr'] >= .90]
    primary = [key for key in eligible if key.startswith('tone')]
    other = sorted((k for k in eligible if k not in primary),
                   key=lambda k: metrics[k]['rawcorr'], reverse=True)
    if shadow and 'tone1' not in primary:
        order = other + primary
    else:
        order = primary + other
    if not order:
        return [], None
    for key in order[1:]:
        reason = pair(order[0], key)
        if reason:
            return [order[0], key], reason
    return order[:1], None


def refine(raw, center, initial, projected, shadow):
    """Change the illumination estimate before measuring portrait quality."""
    if shadow:
        full = cv2.GaussianBlur(center.astype('f')-raw, (0, 0), .46)
        bias = .28*initial + .72*full
    else:
        bias = .66*initial
    offset = quant(raw.astype('f')+bias).astype('i')-raw
    face, display = put(raw, offset, projected)
    return face, display, offset

@dataclass
class Trial:
    name: str
    face: np.ndarray
    display: np.ndarray
    response: np.ndarray
    scores: dict


def trial(raw, key, face, display, response):
    m = anchor.measurements(raw, {0: display})[0]
    m.update(eligible=bool(sharp.acceptable(m)), rawcorr=shared.replay(raw, face)[1]['correlation'],
             clarity=shared.measure(raw, face)['detail'])
    return Trial(key, face, display, response, m)


def distinct(a, b, infer):
    for x, y in ((a.face, b.face), (a.display, b.display)):
        if not (tone.different(x, y) and tone.different(y, x)):
            return None
    fine = shared.distance(shared.band(a.display, (.8, 4.)), shared.band(b.display, (.8, 4.)))
    return opening.change(opening.measure(a.face, infer), opening.measure(b.face, infer), fine)


def predict(pic, weights, profiles, threshold, moments, decode, infer):
    """Return selected names, the distinction reason and all trials for audit."""
    _validate(pic, 512)
    raw = BlockMeanCamera(8).forward(pic)
    preferred = tone.prefer_adjustment(raw, profiles, threshold)
    shadow = preferred and np.median(tone.region(raw)@np.array([.114, .587, .299])) < 90
    trials = {}
    for t in (int(preferred), 1-int(preferred)):
        q = tone.propose(raw, weights, (None, profiles[0])[t], decode)
        name = f'tone{t}'
        trials[name] = trial(pic, name, q.face, q.response.preview(q.face), q.response.cuts)
    guides = iter(scene(raw, *moments))
    _, center = next(guides)
    initial = field(raw, center)
    for name, guide in guides:
        draft = decode(cv2.resize(guide, (512, 512), interpolation=cv2.INTER_CUBIC))
        projected, _ = put(raw, initial, draft)
        face, display, shift = refine(raw, center, initial, projected, shadow)
        trials[name] = trial(pic, name, face, display, shift)
    keep, reason = choose(list(trials), {k: v.scores for k, v in trials.items()},
                          lambda i, j: distinct(trials[i], trials[j], infer), shadow)
    return keep, reason, trials
