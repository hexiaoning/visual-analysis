"""Blind two-segment motion fitting with an explicit phase ambiguity."""
import cv2
import numpy as np
from scipy.optimize import minimize


def power(u, v, span, angle, rise):
    a = (u*np.cos(angle)+v*np.sin(angle))*span*.5
    b = (-u*np.sin(angle)+v*np.cos(angle))*rise
    left, right = np.sinc(a+b), np.sinc(a-b)
    return .25*(left**2+right**2+2.*left*right*np.cos(2.*np.pi*a))


def fit(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected aligned 512px BGR8')
    y = cv2.cvtColor((pic.astype('f')/255.)**1.7, cv2.COLOR_BGR2GRAY)
    win = cv2.createHanningWindow((512, 512), cv2.CV_32F)
    p = np.abs(np.fft.fftshift(np.fft.fft2(win*(y-y.mean()))))**2
    v, u = np.mgrid[-256:256, -256:256].astype('f')/512.
    radius = np.hypot(u, v)
    keep = (radius > .05) & (radius < .275) & (u > 0.)
    p = np.log(cv2.GaussianBlur(p, (0, 0), 1.45)+.035)
    # Remove radial power falloff while retaining streaks in both directions.
    bins = np.rint(radius*100.).astype(int)
    p -= (np.bincount(bins.ravel(), p.ravel())/np.maximum(1, np.bincount(bins.ravel())))[bins]
    idx = np.flatnonzero(keep)
    if p[keep].std() < .01:
        return None

    def cost(step):
        x, y, obs = [t.ravel()[idx[::step]].astype('d') for t in (u, v, p)]
        obs -= obs.mean()
        obs /= np.linalg.norm(obs)+1.e-12
        def objective(theta):
            pred = np.log(np.maximum(0., power(x, y, *theta))+.00085)
            pred -= pred.mean()
            return -float(obs@pred)/(np.linalg.norm(pred)+1.e-12)
        return objective

    coarse = cost(71)
    grid = [(length, angle, bend) for angle in np.arange(0., np.pi, .11)
            for length in (8., 12., 16., 20., 24., 28.) for bend in (0., 2., 4., 6.)]
    fine = cost(13)
    def refine(seed):
        return minimize(fine, seed, method='L-BFGS-B',
                        bounds=[(5., 29.), (-.5, np.pi+.5), (0., 8.)])
    result = min((refine(seed) for seed in sorted(grid, key=coarse)[:4]), key=lambda t:t.fun)
    # Compete against the nested straight-line model with a smaller angular step.
    straight = [(length, angle, 0.) for length in range(6, 30, 2)
                for angle in np.arange(0., np.pi, .065)]
    linear = minimize(fine, min(straight, key=coarse), method='L-BFGS-B',
                      bounds=[(5., 29.), (-.5, np.pi+.5), (0., 0.)])
    if linear.fun <= result.fun+.01:
        result = linear
    span, angle, bend = result.x
    return float(span), float(angle%np.pi), float(bend), float(-result.fun)


def kernel(span, angle, bend):
    if not 4. <= span <= 29. or not abs(bend) <= 8. or not np.isfinite(angle):
        raise ValueError('invalid motion geometry')
    t = (np.arange(1024)+.5)/1024.-.5
    h = bend*(.5-2.*np.abs(t))
    x = 16.+span*t*np.cos(angle)-h*np.sin(angle)
    y = 16.+span*t*np.sin(angle)+h*np.cos(angle)
    p = np.zeros((33, 33), 'f')
    for i in (0, 1):
        for j in (0, 1):
            u, v = x.astype(int)+i, y.astype(int)+j
            np.add.at(p, (v, u), (1.-abs(x-u))*(1.-abs(y-v)))
    return p/p.sum()


def invert(pic, psf, penalty=2., gamma=1.7):
    """Use the complex transfer function of correlation, preserving the phase."""
    target = (pic.astype('f')/255.)**gamma
    n = 576
    h = np.zeros((n, n), 'f')
    h[:33, :33] = psf
    corr = np.conj(np.fft.rfft2(np.roll(h, (-16, -16), axis=(0, 1))))
    f = (np.fft.fftfreq(n)[:, None]**2+np.fft.rfftfreq(n)[None, :]**2).astype('f')
    inv = np.conj(corr)/(abs(corr)**2+penalty*(.00002+.004*f+.02*f*f))
    r = np.minimum(np.arange(n), n-np.arange(n)).astype('f')/39.
    taper = np.exp(-.5*(r[:, None]**4+r[None, :]**4))
    inv = np.fft.rfft2(np.fft.irfft2(inv)*taper)
    inv /= inv[0, 0].copy()
    def solve(x):
        pad = np.pad(x, ((32, 32), (32, 32), (0, 0)), mode='reflect')
        z = np.fft.irfft2(np.fft.rfft2(pad, axes=(0, 1))*inv[..., None], axes=(0, 1))
        return z[32:-32, 32:-32]
    latent = solve(target)
    for step in range(2):
        latent = np.maximum(latent, target*.035).clip(0., 1.)
        error = target-cv2.filter2D(latent, -1, psf)
        latent += .48*solve(error)
    z = 255.*np.maximum(latent, target*.035).clip(0., 1.)**(1./gamma)
    if penalty >= 4.:
        delta = z-pic
        gray = cv2.cvtColor(delta, cv2.COLOR_BGR2GRAY)[..., None]
        z = pic+gray+.6*cv2.GaussianBlur(delta-gray, (0, 0), 1.7)
    return np.rint(z).clip(0, 255).astype('u1')


def spread(pic):
    """Prefer concentrated gradients to smeared or doubled edges."""
    y = cv2.cvtColor(pic[64:-64, 64:-64], cv2.COLOR_BGR2GRAY).astype('f')
    scores = []
    for s in (1., 2.):
        low = cv2.GaussianBlur(y, (0, 0), s)
        a, b = [cv2.Sobel(low, -1, i, 1-i, scale=.125) for i in (0, 1)]
        energy = a*a+b*b
        scores.append(np.mean((energy+.1)**.35)/(np.mean(energy)+.1)**.35)
    return float(np.mean(scores))


def resolve(pic, params):
    from portrait_quantized_optics_1211 import block_signal
    from portrait_radiometric_bank_1210 import replay
    span, angle, rise, score = params
    penalty = 7. if block_signal(pic) >= .12 else 1.
    pool, records = [], []
    for side in (1, -1):
        psf = kernel(span, angle, rise*side)
        z = invert(pic, psf, penalty)
        residual = replay(z, psf, 1.7).astype('f')-pic
        pool.append(z)
        records.append(dict(spread=spread(z), rmse=float(np.sqrt(np.mean(residual**2))),
                            peak=float(np.abs(residual).max())))
    j = int(records[1]['spread'] < records[0]['spread'])
    return np.stack(pool), dict(index=j, rows=records, penalty=penalty)


def refine(pic, pool, params, report, gamma=1.7):
    from portrait_radiometric_bank_1210 import polish, replay
    from portrait_quantized_optics_1211 import constrain
    span, angle, rise, score = params
    j = report['index']
    psf = kernel(span, angle, rise if j == 0 else -rise)
    z = polish(pic, pool[j], psf, gamma, 20)
    z = constrain(pic, z, psf, gamma)
    err = replay(z, psf, gamma).astype('f')-pic
    peak = float(abs(err).max())
    rmse = float(np.sqrt(np.mean(err**2)))
    valid = peak <= 255*.018 and rmse <= 255*.0055
    return z, dict(peak=peak, rmse=rmse, valid=valid, gamma=gamma)


def retry(pic, params, info):
    """If linear-light replay fails, test alternate response curves without relaxing bounds."""
    span, angle, rise, _ = params
    j = info['index']
    psf = kernel(span, angle, rise if j == 0 else -rise)
    options = []
    for gamma in (1.3, 2.1):
        latent = invert(pic, psf, info['penalty'], gamma)
        z, audit = refine(pic, [latent, latent], params, info, gamma)
        options.append((z, audit))
    return min(options, key=lambda item: (not item[1]['valid'], item[1]['rmse']))


def recover(pic):
    params = fit(pic)
    if params is None or params[-1] < .75 or params[2] < 1.:
        return None, dict(valid=False, params=params)
    pool, info = resolve(pic, params)
    z, audit = refine(pic, pool, params, info)
    if not audit['valid']:
        z, audit = retry(pic, params, info)
    return (z if audit['valid'] else None), dict(params=params, **info, **audit)