"""Fit a local glare hypothesis, then condition two single-image decodes."""
import cv2
import numpy as np

from portrait_carrier_1203 import ROI, byte, smooth
from portrait_contour_fusion_1215 import luminance
from portrait_native_grid_1213 import suppress


def reflection(view):
    """Test a Gaussian highlight against a locally curved brightness field."""
    y = luminance(view)
    island = smooth(y, 3.)-smooth(y, 13.)
    mask = (island == cv2.dilate(island, np.ones((19, 19), 'u1'))) & (island > 19.)
    v, u = np.indices(y.shape)
    mask &= (abs(v-226) < 56) & (abs(u-256) < 148) & (y > 168)
    points = np.argwhere(mask)
    points = sorted(points, key=lambda p: -island[tuple(p)])[:6]
    best, field = 0., np.zeros_like(y)
    a, b = np.mgrid[-24:25, -24:25].astype('f')/24.
    poly = np.stack([np.ones_like(a), a, b, a*b, a*a, b*b], -1).reshape(-1, 6)
    q, _ = np.linalg.qr(poly)
    def residual(x):
        return x-q@(q.T@x)
    for row, col in points:
        patch = y[row-24:row+25, col-24:col+25].ravel()
        obs = residual(patch)
        power = float(obs@obs)
        for radius in (5., 7., 9., 11., 14.):
            for dy in (-3, 0, 3):
                for dx in (-3, 0, 3):
                    basis = np.exp(-((24*a-dy)**2+(24*b-dx)**2)/(2.*radius**2))
                    r = residual(basis.ravel())
                    k = float((obs@r)/(r@r+1.e-6))
                    score = float(k*k*(r@r)/(power+2401.*4.))
                    if 25. < k < 125. and score > max(.36, best):
                        best = score
                        field = k*np.exp(-((u-col-dx)**2+(v-row-dy)**2)/(2.*radius**2))
    return byte(view.astype('f')-field[..., None]), best


def condition(pic, matrix):
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError('expected affine alignment')
    clean = cv2.warpAffine(suppress(pic), matrix, (512, 512),
                           flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    view, score = reflection(clean)
    y = luminance(view)
    lo, hi = np.percentile(y[ROI], [1., 99.])
    gain = np.clip(195./max(hi-lo, 60.), .8, 2.)
    shadow = (view.astype('f')-lo)*gain+22.
    return view, shadow, score


def guide(shadow, radius):
    if not 2. <= radius <= 10.:
        raise ValueError('unsupported blur')
    f = np.arange(512, dtype='f')/1024.
    h = np.exp(-2.*np.pi**2*radius**2*(f[:, None]**2+f**2))
    y = cv2.cvtColor(shadow.astype('f'), cv2.COLOR_BGR2GRAY)
    boost = (1.-h)*h/(h*h+.013)
    shift = cv2.idct(cv2.dct(y)*boost)
    return byte(shadow+np.clip(shift, -56., 56.)[..., None])


def hypotheses(pic, matrix, decode):
    view, shadow, score = condition(pic, matrix)
    first = decode(guide(shadow, 6.))
    other = cv2.flip(decode(cv2.flip(guide(shadow, 8.), 1)), 1)
    return np.stack([first, other]), score


def regional(pool):
    """Balance contrast inside feathered regions. Retain the base outside them."""
    if pool.shape != (3, 512, 512, 3) or pool.dtype != np.uint8:
        raise ValueError('expected three aligned portraits')
    v, u = np.indices((512, 512), dtype='f')
    def ellipse(x, y, w, h):
        r = ((u-x)/w)**2+((v-y)/h)**2
        return np.clip((1.3-r)*1.5, 0., 1.)
    eyes = np.maximum(ellipse(191, 220, 65, 50), ellipse(321, 220, 65, 50))
    nose = ellipse(256, 295, 53, 50)
    lips = ellipse(256, 367, 90, 45)
    full = np.maximum.reduce([eyes, nose, lips])
    base = pool[0].astype('f')
    def band(pic):
        gray = luminance(pic)
        return gray-smooth(gray, 15.)
    def rms(y):
        return np.sqrt(smooth(y*y, 22.)+49.)
    a = band(pool[0])
    def transfer(pic):
        b = band(pic)
        return b*np.clip(rms(a)/rms(b), .45, 1.55)-a
    p, q = map(transfer, pool[1:])
    # Match eye and mouth hypotheses independently, keeping transitions smooth.
    weight = smooth(full, 5.)
    split = smooth(eyes, 6.)
    return np.stack([byte(base+(weight*diff)[..., None])
                     for diff in (p, q, split*p+(1.-split)*q, split*q+(1.-split)*p)])


def relight(view, decoded):
    """Match the low-frequency illumination of the measured crop before screening."""
    x, y = luminance(view), luminance(decoded)
    detail = y-smooth(y, 1.6)
    light = smooth(view.astype('f')-decoded.astype('f'), 15.)
    # Avoid washing out the latent when the observation has very little contrast.
    level = np.clip((np.std(x[ROI])+5.)/(np.std(y[ROI])+5.), .65, 1.)
    return byte(decoded.astype('f')+.84*light+(.45*detail+(level-1.)*(y-smooth(y, 15.)))[..., None])


def restore_tone(view, decoded):
    """Preserve detail contrast and compensate only for spatially broad color changes."""
    x, y = luminance(view), luminance(decoded)
    scale = np.clip(np.std(x[ROI])/max(np.std(y[ROI]), 1.), .55, 1.)
    delta = smooth(x-scale*y, 18.)
    z = y*scale+delta+(1.35-scale)*(y-smooth(y, 1.25))
    # Only borrow chroma from the broad field, without painting over edges.
    chroma = view.astype('f')-x[..., None]
    return byte(z[..., None]+smooth(chroma, 5.))


def shortlist(pic, matrix, pool, calibration, detect, vectors):
    """Compare glare-conditioned hypotheses to the glare-adjusted measurement."""
    from portrait_carrier_1203 import evaluate
    view, _, score = condition(pic, matrix)
    if not score:
        # The deconvolution branch is for isolated highlights only.
        return [], dict(glare=score, ids=[])
    candidates = np.stack([pool[0], *(restore_tone(view, z) for z in pool[1:])])
    report = evaluate(view, candidates, calibration, detect, vectors)
    report['glare'] = score
    return candidates[report['ids']], report


def consensus(view, pool):
    """Combine two orientations only where their local contrast agrees."""
    if pool.shape != (3, 512, 512, 3) or pool.dtype != np.uint8:
        raise ValueError('expected three aligned portraits')
    x = luminance(view)
    y, z = map(luminance, pool[1:])
    a = y-smooth(y, 6.)
    b = z-smooth(z, 6.)
    support = np.clip(2*smooth(a*b, 8.)/(smooth(a*a+b*b, 8.)+4.), 0., 1.)
    avg = y+.5*support*(z-y)
    mean = smooth(avg, 14.)
    level = smooth(x, 14.)
    mid = avg-mean
    # Retain the sign of the eye and lip edges under local contrast normalization.
    weight = np.clip(np.sqrt((smooth((x-level)**2, 22.)+64.)/
                             (smooth(mid**2, 22.)+64.)), .45, 1.)
    gray = level+weight*mid+(1.25-weight)*(avg-smooth(avg, 2.2))
    return byte(gray[..., None]+smooth(view.astype('f')-x[..., None], 4.))


def multiscale(view, pool):
    """Keep the dominant geometry and share the fine, direction-consistent residual."""
    avg = luminance(consensus(view, pool))
    y = luminance(pool[1])
    broad = smooth(y, 8.)
    mid = smooth(y, 1.55)-broad
    fine = avg-smooth(avg, 1.55)
    return byte(pool[1].astype('f')+(broad+1.2*mid+1.15*fine-y)[..., None])


def propose(pic, matrix, decode, calibration, detect, vectors):
    """Generate a reflection-specific pool. Abstain if no isolated spot is found."""
    from portrait_carrier_1203 import evaluate
    view, shadow, score = condition(pic, matrix)
    if score == 0.:
        return np.empty((0, 512, 512, 3), 'u1'), dict(glare=0., ids=[])
    first = decode(guide(shadow, 6.))
    other = cv2.flip(decode(cv2.flip(guide(shadow, 8.), 1)), 1)
    merged = multiscale(view, np.stack([view, first, other]))
    pool = np.stack([first, other, merged])
    report = evaluate(view, pool, calibration, detect, vectors)
    report['glare'] = score
    return pool[report['ids']], report