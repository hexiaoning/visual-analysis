"""Single-crop spectral fit with alternative camera response hypotheses."""
import cv2
import numpy as np
from scipy.special import j1
from scipy.optimize import minimize


def transfer(x, y, size, angle):
    if angle is None:
        z = 2*np.pi*size*np.maximum(1.e-7, np.hypot(x, y))
        return (2*j1(z)/z)*np.sinc(x)*np.sinc(y)
    return np.sinc(size*(x*np.cos(angle)+y*np.sin(angle))) * (np.sinc(x)*np.sinc(y))**2


def fit(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected a 512px BGR8 image')
    y, x = np.mgrid[-256:256, -256:256].astype('f')/512.
    radius = np.hypot(x, y)
    roi = (radius > .035) & (radius < .29)
    lum = cv2.cvtColor((pic.astype('f')/255.)**1.65, cv2.COLOR_BGR2GRAY)
    window = cv2.createHanningWindow((512, 512), cv2.CV_32F)
    power = abs(np.fft.fftshift(np.fft.fft2(window*(lum-lum.mean()))))**2
    signal = np.log(cv2.GaussianBlur(power, (0, 0), 1.6)+.06)
    # Remove both the broad natural-image slope and local frequency bias.
    signal -= cv2.GaussianBlur(signal, (0, 0), 13.)
    points = np.flatnonzero(roi)[::13]
    u, v, obs = [a.ravel()[points].astype('d') for a in (x, y, signal)]
    obs -= obs.mean()
    norm = np.linalg.norm(obs)
    if norm < 1.e-5:
        return None

    def objective(p):
        h = transfer(u, v, p[0], p[1] if len(p) == 2 else None)
        # Measure oscillations after fitting away the broad radial envelope.
        pred = np.log(h*h+.0005)
        pred -= pred.mean()
        return -float(obs@pred)/(norm*np.linalg.norm(pred)+1.e-8)

    def refine(grid, bounds):
        seed = min(grid, key=objective)
        return minimize(objective, seed, method='L-BFGS-B', bounds=bounds)
    disk = refine(([r] for r in np.arange(1.5, 10., .25)), [(1., 11.)])
    line = refine(([r, a] for r in range(5, 27, 2) for a in np.arange(0., np.pi, .09)),
                  [(3., 30.), (-np.pi, 2*np.pi)])
    result = min((disk, line), key=lambda z: z.fun)
    return float(result.x[0]), (float(result.x[1]%np.pi) if result is line else None), -float(result.fun)


def kernel(size, angle):
    # Area-integrate a circular pupil or a bilinearly sampled line.
    k = 33
    if angle is None:
        y, x = np.indices((k*17, k*17), dtype='f') - (k*17-1)/2
        p = cv2.resize((x*x+y*y <= (17*size)**2).astype('f'), (k, k), interpolation=cv2.INTER_AREA)
    else:
        t = np.linspace(-.5, .5, 1025)*size
        x = 16+t*np.cos(angle)
        y = 16+t*np.sin(angle)
        p = np.zeros((k, k), 'f')
        for i in (0, 1):
            for j in (0, 1):
                u, v = x.astype(int)+i, y.astype(int)+j
                np.add.at(p, (v, u), (1-abs(x-u))*(1-abs(y-v)))
    return p / p.sum()


def replay(z, psf, gamma):
    linear = (z.astype('f')/255.)**gamma
    return np.rint(255*cv2.filter2D(linear, -1, psf).clip(0, 1)**(1./gamma)).astype('u1')


def restore(pic, psf, gamma, *, noise_gain=1.):
    """Iteratively solve in linear light, damping noise and clipping overshoot."""
    if (pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or psf.shape != (33, 33)
            or not np.isclose(psf.sum(), 1.) or np.any(psf < 0) or not .6 <= gamma <= 3.):
        raise ValueError('invalid camera parameters')
    n = 576
    pad = np.pad((pic.astype('f')/255.)**gamma, ((32, 32), (32, 32), (0, 0)), mode='reflect')
    h = np.zeros((n, n), 'f')
    h[:33, :33] = psf
    h = np.fft.rfft2(np.roll(h, (-16, -16), axis=(0, 1)))
    f = (np.fft.fftfreq(n)[:, None]**2 + np.fft.rfftfreq(n)[None, :]**2).astype('f')
    if not 1 <= noise_gain <= 128:
        raise ValueError("invalid noise amplification penalty")
    penalty = noise_gain*(.000035 + .007*f + .025*f*f)
    inv = (np.conj(h)/(abs(h)**2 + penalty))[..., None]
    # Localize the inverse impulse response to avoid wrap-around ringing.
    r = np.minimum(np.arange(n), n-np.arange(n)).astype('f')/32
    taper = np.exp(-.5*(r[:, None]**4+r[None, :]**4))[..., None]
    inv = np.fft.rfft2(np.fft.irfft2(inv, axes=(0, 1))*taper, axes=(0, 1))
    inv /= inv[0, 0].copy()
    z = np.fft.irfft2(np.fft.rfft2(pad, axes=(0, 1))*inv, axes=(0, 1))
    # The reflected continuation need not be physically valid for diagonal motion.
    # Recompute the residual with the camera's actual image boundary convention.
    z = z[32:-32, 32:-32].copy()
    target = pad[32:-32, 32:-32]
    for _ in range(2):
        z = np.maximum(z, target*.04).clip(0., 1.)
        err = target-cv2.filter2D(z, -1, psf)
        e = np.pad(err, ((32, 32), (32, 32), (0, 0)), mode='reflect')
        step = np.fft.irfft2(np.fft.rfft2(e, axes=(0, 1))*inv, axes=(0, 1))
        z += .5*step[32:-32, 32:-32]
    return np.rint(255*np.maximum(z, target*.04).clip(0., 1.)**(1./gamma)).astype('u1')


def proposals(pic, params):
    size, angle, confidence = params
    if confidence < .35:
        return
    psf = kernel(size, angle)
    for gamma in (1.65, 1., 2.3):
        z = restore(pic, psf, gamma)
        error = replay(z, psf, gamma).astype('f')-pic
        yield z, gamma, float(np.sqrt(np.mean(error**2))), float(np.max(np.abs(error)))


def echoes(z, size, angle):
    """Detect repeated directional edge energy at the estimated shutter span."""
    gray = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype('f')
    band = gray-cv2.GaussianBlur(gray, (0, 0), 1.5)
    energy = np.abs(band)
    energy -= cv2.GaussianBlur(energy, (0, 0), 5.)
    energy = energy[96:448, 80:432]
    ac = np.fft.irfft2(np.abs(np.fft.rfft2(energy))**2, s=energy.shape, axes=(0, 1))
    ac /= max(1., float(ac[0, 0]))
    if angle is None:
        angles = np.linspace(0., np.pi, 24, endpoint=False)
        span = 2*size
    else:
        angles = np.array([angle])
        span = size
    u = np.rint(np.cos(angles)*span).astype(int)
    v = np.rint(np.sin(angles)*span).astype(int)
    return float(np.mean(np.maximum(0., ac[v, u])))


def choose(pic, pool, params):
    """Reject excessive replay error. Rank nearly identical inversions by artifacts."""
    size, angle, _ = params
    psf = kernel(size, angle)
    scores = []
    for z, gamma in pool:
        error = replay(z, psf, gamma).astype('f')-pic
        rmse = float(np.sqrt(np.mean(error**2)))
        peak = float(np.max(np.abs(error)))
        echo = echoes(z, size, angle)
        scores.append(dict(gamma=gamma, rmse=rmse, peak=peak, echo=echo,
                           cost=echo+.03*rmse, valid=rmse <= 255*.0055 and peak <= 255*.018))
    ids = [i for i, s in enumerate(scores) if s['valid']]
    return min(ids, key=lambda j: scores[j]['cost']) if ids else None, scores


def response(pic, psf):
    """Find the response that best cancels energy at spectral zeros of the PSF."""
    window = cv2.createHanningWindow((512, 512), cv2.CV_32F)
    h = abs(np.fft.rfft2(psf, s=window.shape, axes=(0, 1)))
    r = np.hypot(np.fft.fftfreq(512)[:, None], np.fft.rfftfreq(512)[None, :])
    ids = (r > .04) & (r < .22) & (h < .006)
    def score(g):
        lum = cv2.cvtColor((pic.astype('f')/255.)**g, cv2.COLOR_BGR2GRAY)
        power = abs(np.fft.rfft2((lum-lum.mean())*window))**2
        local = cv2.GaussianBlur(power, (0, 0), 5.)
        return float(np.mean(power[ids]/(local[ids]+1.e-10)))
    if ids.sum() < 20:
        return 1.65
    return min((1.+j*.15 for j in range(11)), key=score)


def polish(pic, z, psf, gamma, steps=40):
    """Bounded linear-light refinement using the adjoint of reflected convolution."""
    nz = np.where(psf > 0)
    p = int(np.max(np.abs(np.array(nz)-16)))
    if not p:
        return pic.copy()
    k = psf[16-p:17+p, 16-p:17+p]
    target = (pic.astype('f')/255.)**gamma
    x = (z.astype('f')/255.)**gamma
    y = x
    for i in range(steps):
        err = target - cv2.filter2D(y, -1, k)
        grad = cv2.filter2D(np.pad(err, ((p, p), (p, p), (0, 0))), -1, k[::-1, ::-1],
                            borderType=cv2.BORDER_CONSTANT)
        grad[p+1:2*p+1] += grad[p-1::-1]
        grad[-2*p-1:-p-1] += grad[:-p-1:-1]
        grad[:, p+1:2*p+1] += grad[:, p-1::-1]
        grad[:, -2*p-1:-p-1] += grad[:, :-p-1:-1]
        new = np.clip(y+.55*grad[p:-p, p:-p], 0., 1.)
        y = new + (i/(i+3))*(new-x)
        x = new
    return np.rint(255*x**(1./gamma)).astype('u1')


def repair(pic, z, psf, gamma, steps=12):
    """Cyclic projection onto violated exposure slabs, retaining reflected boundaries."""
    y = (z.astype('f')/255.)**gamma
    k = psf.shape[0]//2
    dy, dx = np.where(psf > 0)
    w = psf[dy, dx]
    dy, dx = dy-k, dx-k
    target = pic.astype('f')
    best = z
    best_error = (256., 256.)
    for j in range(steps+1):
        x = np.rint(255*y**(1./gamma)).astype('u1')
        err = replay(x, psf, gamma).astype('f')-target
        score = float(abs(err).max()), float(np.mean(err*err))
        if score < best_error:
            best_error, best = score, x
        indices = np.argwhere(abs(err) > 4.)
        if not len(indices) or len(indices) > 4096 or j == steps:
            break
        for v, u, c in indices:
            rows = 511-np.abs(np.abs(v+dy)-511)
            cols = 511-np.abs(np.abs(u+dx)-511)
            values = y[rows, cols, c]
            d = (target[v, u, c]/255.)**gamma - w@values
            free = (values < 1.) if d > 0 else (values > 0.)
            weight = w*free
            if (rows != v+dy).any() or (cols != u+dx).any():
                _, ids = np.unique(rows*512+cols, return_inverse=True)
                denom = np.square(np.bincount(ids, weights=weight)).sum()
            else:
                denom = weight@weight
            if denom > 0:
                np.add.at(y[:, :, c], (rows, cols), (.75*d/denom)*weight)
                y[rows, cols, c] = np.clip(y[rows, cols, c], 0., 1.)
    return best


def recover(pic):
    """Return the candidate and diagnostics. Withhold it when valid is false."""
    params = fit(pic)
    if params is None or params[2] < .35:
        return None, dict(valid=False, fit=params)
    psf = kernel(*params[:2])
    g = response(pic, psf)
    z = polish(pic, restore(pic, psf, g), psf, g, 32)
    z = repair(pic, z, psf, g)
    _, scores = choose(pic, [(z, g)], params)
    return z, dict(scores[0], fit=params)