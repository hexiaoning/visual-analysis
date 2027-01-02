"""Binocular appearance hypotheses from one registered exposure. Research only."""
from functools import lru_cache
from itertools import product
import cv2
import numpy as np


CENTERS = (193, 319)


def eye(aperture, gaze_x, gaze_y, tilt):
    """Render luminance contrast relative to the surrounding skin."""
    if not (0 <= aperture <= 24 and abs(gaze_x) <= 16 and abs(gaze_y) <= 10
            and abs(tilt) <= .4):
        raise ValueError("unsupported eye geometry")
    y, x = np.indices((64, 96), dtype='f')
    x -= 48
    y -= 32
    y -= tilt*x
    arch = np.maximum(0., 1.-(x/31.)**2)
    taper = np.minimum(1., 4.*arch)
    upper = 2.-.66*aperture*arch
    lower = 2.+.34*aperture*arch
    opening = taper*np.clip(.5+np.minimum(y-upper, lower-y), 0., 1.)
    if not aperture:
        opening.fill(0.)
    dx, dy = x-gaze_x, y-gaze_y
    radius = np.hypot(dx, dy)
    iris = np.clip(12.5-radius, 0., 1.)
    sclera = 34.-.6*abs(x)-16.*np.exp(-abs(y-upper)/3.)
    inside = sclera*(1.-iris)+iris*(-55.-16.*np.exp(-((radius-10.)/1.8)**2)
                                      -26.*np.clip(6.-radius, 0., 1.))
    lid = np.exp(-.5*((y-upper)/1.45)**2)
    crease = np.exp(-.5*((y-upper+6.)/1.7)**2)
    rim = np.exp(-.5*((y-lower)/1.15)**2)
    image = inside*opening-taper*(46.*lid+12.*crease+13.*rim)
    return image, opening*iris


def band(y):
    return y-cv2.GaussianBlur(y, (0, 0), 8.)


@lru_cache(maxsize=1)
def templates():
    """Generate once, search on the half-resolution grid."""
    bank = []
    for h, gx, gy, tilt in product((0, 6, 12, 18, 23), (-12, -6, 0, 6, 12),
                                    (-8, -3, 3), (-.18, 0., .18)):
        if h == 0 and (gx or gy != -3):
            continue
        model = eye(h, gx, gy, tilt)[0]
        for sx, sy in ((1.5, 1.5), (4., 4.), (9., 2.), (2., 8.), (10., 5.)):
            blurred = cv2.GaussianBlur(model, (0, 0), sx, sigmaY=sy)
            small = cv2.resize(band(blurred), (48, 32), interpolation=cv2.INTER_AREA)
            bank.append(((h, gx, gy, tilt, sx, sy), small[6:26, 6:42].copy()))
    return bank


def fit(y, *, stratified=False):
    """Couple gaze and opening, allowing different eye centers and slopes."""
    if y.shape != (512, 512) or y.dtype != np.uint8:
        raise ValueError("expected a 512px grayscale observation")
    high = band(y.astype('f'))
    best = {}
    for cx in CENTERS:
        search = cv2.resize(high[206:274, cx-52:cx+52], (52, 34), interpolation=cv2.INTER_AREA)
        if search.std() < 1.:
            return []
        v, u = np.indices((15, 17), dtype='f')
        penalty = .001*((v-7)**2+(u-8)**2)
        for params, templ in templates():
            h, gx, gy, tilt, sx, sy = params
            key = (h, gx, gy, sx, sy)
            surface = cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED)-penalty
            _, score, _, (ix, iy) = cv2.minMaxLoc(surface)
            old = best.setdefault(key, {})
            if cx not in old or old[cx][0] < score:
                crop = search[iy:iy+20, ix:ix+36]
                gain = float(np.clip(np.mean((crop-crop.mean())*templ)/(templ.var()+.01), .25, 1.4))
                old[cx] = (score, cx+2*(ix-8), 240+2*(iy-7), tilt, gain)
    scored = []
    for key, pair in best.items():
        left, right = pair.values()
        value = .5*(left[0]+right[0])-.003*abs(left[2]-right[2])
        if min(left[0], right[0]) >= .25:
            scored.append((value, key, (left, right)))
    if stratified:
        # Blur can make an open eye appear narrower. Do not spend all slots
        # on different gaze directions with the same aperture.
        selected = []
        for lo, hi in ((0, 6), (12, 12), (18, 23)):
            candidates = [q for q in scored if lo <= q[1][0] <= hi]
            if candidates:
                selected.append(max(candidates))
        if selected:
            def distance(a, b):
                return np.linalg.norm(np.subtract(a[1][:3], b[1][:3]))
            other = [q for q in scored if min(distance(q, t) for t in selected) >= 6]
            if other:
                selected.append(max(other))
        return sorted(selected, reverse=True)
    selected = []
    for entry in sorted(scored, reverse=True):
        h, gx, gy = entry[1][:3]
        if all(abs(h-q[1][0]) >= 6 or (h and q[1][0] and
               np.hypot(gx-q[1][1], gy-q[1][2]) >= 6) for q in selected):
            selected.append(entry)
        if len(selected) == 4:
            break
    return selected


def render(raw, center, valid, hypothesis, amount):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or center.shape != raw.shape
            or center.dtype != raw.dtype or valid.shape != raw.shape[:2]
            or not np.isfinite(valid).all() or not 0 <= amount <= 1):
        raise ValueError("invalid face, support or mixing weight")
    _, (h, gx, gy, sx, sy), pair = hypothesis
    result = center.copy()
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    signal = cv2.GaussianBlur(y, (0, 0), 1.)-cv2.GaussianBlur(y, (0, 0), 3.5)
    base = band(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f'))
    yy, xx = np.indices((64, 96), dtype='f')
    mask = np.clip(2.5*(1.-((xx-48)/44.)**2-((yy-32)/26.)**2), 0., 1.)
    for score, x, v, tilt, gain in pair:
        roi = np.s_[v-32:v+32, x-48:x+48]
        model, iris = eye(h, gx, gy, tilt)
        glint = signal[roi]*iris
        j, k = np.unravel_index(glint.argmax(), glint.shape)
        if glint[j, k] >= 4.:
            model += iris*min(90., 6.*float(glint[j, k]))*np.exp(-((xx-k)**2+(yy-j)**2)/3.)
        predicted = cv2.GaussianBlur(model, (0, 0), .75)
        delta = np.clip(gain*band(predicted)-base[roi], -70., 70.)
        weight = mask*amount*np.clip((score-.25)/.4, 0., 1.)*(valid[roi] >= .999)
        result[roi] = np.rint(center[roi]+(weight*delta)[..., None]).clip(0, 255).astype('uint8')
    return result


def generate(raw, center, valid, *, stratified=False):
    params = fit(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), stratified=stratified)
    frames = [center]
    for amount in (.85, .45):
        frames.extend(render(raw, center, valid, p, amount) for p in params)
    return np.stack(frames), params