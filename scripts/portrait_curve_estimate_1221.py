"""Blind fit of arced or off-centre two-leg camera motion, on one BGR8 crop."""
import cv2
import numpy as np
from scipy.optimize import minimize
from portrait_bent_motion_1220 import fit as initialize, spread, invert


def kernel(span, angle, rise, pivot, arc):
    if not (4. <= span <= 29. and np.isfinite(angle) and 0. <= rise <= 8.
            and abs(pivot) <= .32 and 0. <= arc <= 1.):
        raise ValueError('invalid trajectory')
    t = (np.arange(768)+.5)/768.-.5
    fold = np.interp(t, [-.5, pivot, .5], [-.5, .5, -.5])
    h = rise*((1.-arc)*fold+arc*(1./3.-4.*t*t))
    x = 16.+span*t*np.cos(angle)-h*np.sin(angle)
    y = 16.+span*t*np.sin(angle)+h*np.cos(angle)
    a, b = x.astype(int), y.astype(int)
    p = np.zeros(33*33)
    for j in (0, 1):
        for k in (0, 1):
            w = (1.-np.abs(a+k-x))*(1.-np.abs(b+j-y))
            p += np.bincount((b+j)*33+a+k, weights=w, minlength=len(p))
    return p.reshape(33, 33)/p.sum()


def objective(pic):
    lum = cv2.cvtColor((pic.astype('f')/255.)**1.7, cv2.COLOR_BGR2GRAY)
    win = cv2.createHanningWindow((512, 512), cv2.CV_32F)
    observed = np.abs(np.fft.rfft2((lum-lum.mean())*win))**2
    observed = cv2.GaussianBlur(observed, (0, 0), 1.45)[::2, ::2]
    r = np.hypot(np.fft.fftfreq(256)[:, None], np.fft.rfftfreq(256))
    ids = np.flatnonzero((r > .045) & (r < .28))
    bins = np.rint(100.*r.ravel()[ids]).astype(int)
    n = np.maximum(1., np.bincount(bins))
    def whiten(field):
        a = field.ravel()[ids].astype('d')
        a -= (np.bincount(bins, a)/n)[bins]
        return a/(np.linalg.norm(a)+1.e-12)
    target = whiten(np.log(observed+.035))
    def cost(params):
        h = np.fft.rfft2(kernel(*params), s=(256, 256), axes=(0, 1))
        return -float(target@whiten(np.log(np.abs(h)**2+.00075)))
    return cost


def fit(pic):
    start = initialize(pic)
    if start is None or start[3] < .45:
        return None
    length, angle, bend, _ = start
    loss = objective(pic)
    def solve(pivot, arc, seed=None):
        if seed is None:
            seed = (length, angle, max(1., bend), pivot, arc)
        bounds = [(5., 29.), (angle-.3, angle+.3), (.1, 8.),
                  ((0., 0.) if arc else (-.3, .3)), (arc, arc)]
        return minimize(loss, seed, method='L-BFGS-B', bounds=bounds,
                        options={'maxiter':32, 'ftol':1.e-9})
    options = [solve(0., 1.), solve(.09, 0.), solve(-.09, 0.)]
    chosen = min(options, key=lambda z:z.fun)
    # Adjacent spectral lobes can trap a local optimizer at a shorter span.
    for offset in (-4.5, 4.5):
        seed = chosen.x.copy()
        seed[0] += offset
        if 5. <= seed[0] <= 29. and loss(seed) < chosen.fun:
            options.append(solve(seed[3], seed[4], seed))
    chosen = min(options, key=lambda z:z.fun)
    return [*map(float, chosen.x), float(-chosen.fun)]


def reconstruct(pic, params):
    from portrait_quantized_optics_1211 import block_signal, constrain
    from portrait_radiometric_bank_1210 import polish, replay
    psf = kernel(*params[:5]).astype('f')
    gain = 7. if block_signal(pic) >= .12 else 1.
    kernels = (psf, psf[::-1, ::-1].copy())
    pool = [invert(pic, k, gain) for k in kernels]
    scores = list(map(spread, pool))
    j = int(scores[1] < scores[0])
    k = kernels[j]
    options = []
    for gamma in (1.7, 1.3, 2.1):
        seed = pool[j] if gamma == 1.7 else invert(pic, k, gain, gamma)
        q = constrain(pic, polish(pic, seed, k, gamma, 20), k, gamma)
        err = replay(q, k, gamma).astype('f')-pic
        peak = float(abs(err).max())
        rmse = float(np.sqrt(np.mean(err**2)))
        valid = peak <= 255*.018 and rmse <= 255*.0055
        options.append((q, dict(index=j, spread=scores, gain=gain, valid=valid,
                                peak=peak, rmse=rmse, gamma=gamma)))
        if valid:
            break
    return min(options, key=lambda v:(not v[1]['valid'], v[1]['rmse']))


def recover(pic):
    params = fit(pic)
    if params is None or params[-1] < .75 or params[2] < 1.:
        return None, dict(valid=False, params=params)
    result, info = reconstruct(pic, params)
    return (result if info['valid'] else None), dict(params=params, **info)