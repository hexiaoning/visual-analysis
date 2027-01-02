"""Recover observed facial contours using a Gaussian camera and a generated prior."""
import cv2
import numpy as np

from portrait_carrier_1203 import smooth, byte, ROI


def luminance(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected aligned 512px BGR8')
    return cv2.cvtColor(pic.astype('f'), cv2.COLOR_BGR2GRAY)


def estimate(y):
    """Fit log spectral decay before the sensor noise floor, assuming 1/f amplitude."""
    patch = y[ROI]
    w = np.hanning(256)
    spectrum = np.abs(np.fft.rfft2((patch-patch.mean())*np.outer(w, w)))
    radius = np.hypot(np.fft.fftfreq(256)[:, None], np.fft.rfftfreq(256))
    ring = np.rint(radius*128).astype(int)
    amp = np.array([np.median(spectrum[ring == i]) for i in range(4, 24)])
    floor = max(1., np.median(spectrum[(radius > .32) & (radius < .44)]))
    f = np.arange(4, 24)/128.
    # Drop the flat noise tail and use a median of pair slopes.
    valid = amp > 3*floor
    if valid.sum() < 4:
        return 0.
    x = 2*np.pi**2*f[valid]**2
    z = np.log(f[valid]*amp[valid])
    a, b = np.triu_indices(len(x), 3)
    return float(np.sqrt(np.clip(np.median((z[a]-z[b])/(x[b]-x[a])), 0., 81.)))


def fuse(measured, prior):
    """Match contrast locally and invert only the supported residual frequencies."""
    x, y = luminance(measured), luminance(prior)
    sigma = estimate(x)
    if sigma < 1.:
        return prior.copy(), sigma
    degraded = smooth(y, sigma)
    a = smooth(x, 16.)
    b = smooth(degraded, 16.)
    var = np.maximum(0., smooth((x-a)**2, 16.))
    gain = np.sqrt((smooth((degraded-b)**2, 16.)+36.)/(var+36.))
    residual = np.clip((x-a)*np.clip(gain, .5, 2.5)-(degraded-b), -45., 45.)
    f = np.arange(512, dtype='f')/1024.
    freq2 = f[:, None]**2+f**2
    transfer = np.exp((-2*np.pi**2*sigma**2)*freq2)
    inverse = transfer/(transfer**2+.005+freq2*1.5)
    shift = cv2.idct(cv2.dct(residual)*inverse)
    shift = np.clip(shift, -50., 50.)*var/(var+12.)
    return byte(prior.astype('f')+shift[..., None]), sigma


def correct(pic, matrix, prior):
    from portrait_native_grid_1213 import suppress
    clean = cv2.warpAffine(suppress(pic), matrix, (512, 512),
                           flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return fuse(clean, prior)


def steer(measured, prior):
    """Move the prior toward observed edges without importing sensor texture."""
    x, y = luminance(measured), luminance(prior)
    sigma = np.clip(estimate(x), 2., 7.)
    def normalize(z):
        band = z-smooth(z, 16.)
        return byte(128.+48.*band/np.sqrt(36.+smooth(band**2, 12.)))
    src = normalize(smooth(x, 2.5))
    dst = normalize(smooth(y, np.hypot(sigma, 2.5)))
    flow = cv2.calcOpticalFlowFarneback(src, dst, None, .5, 3, 31, 5, 7, 1.5, 0)
    v, u = np.indices(x.shape, dtype='f')
    flow = smooth(flow, 6.)
    flow *= np.minimum(1., 8./np.maximum(.01, np.linalg.norm(flow, axis=2)))[..., None]
    def warp(z, field):
        return cv2.remap(z, u+field[..., 0], v+field[..., 1], cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101)
    err = smooth((src.astype('f')-dst)**2, 10.)
    after = smooth((src.astype('f')-warp(dst, flow))**2, 10.)
    gate = smooth(np.clip(1.8*(err-after)/(err+64.), 0., 1.), 7.)
    return warp(prior, flow*gate[..., None])


def attenuate(pic):
    """Limit correction to narrow high-frequency peaks, preserving coarse edges."""
    y = luminance(pic)
    win = np.outer(np.hanning(64), np.hanning(64)).astype('f')
    f = np.fft.fftfreq(64)
    radius = np.hypot(f[:, None], f)
    delta = np.zeros_like(y)
    weight = np.zeros_like(y)
    for v in range(0, 449, 32):
        for u in range(0, 449, 32):
            region = np.s_[v:v+64, u:u+64]
            patch = y[region]
            ft = np.fft.fft2((patch-patch.mean())*win)
            power = np.abs(ft)**2
            high = power[radius > .18]
            limit = .012*(high.sum()+1.e6)
            if high.max() <= limit:
                continue
            scale = np.minimum(1., np.sqrt(limit/np.maximum(power, 1.)))
            scale[radius <= .18] = 1.
            delta[region] += np.fft.ifft2(ft*(scale-1.)).real*win
            weight[region] += win**2
    return byte(pic.astype('f')+(delta/np.maximum(.4, weight))[..., None])


def propose(pic, matrix, decode, calibration, detect, vectors):
    """Screen a single crop against its own measurements. No reference is used."""
    from portrait_native_grid_1213 import generate, suppress
    from portrait_carrier_1203 import evaluate
    prior = generate(pic, matrix, decode)
    def align(x):
        return cv2.warpAffine(x, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
    raw, clean = align(pic), align(suppress(pic))
    residual, sigma = fuse(clean, prior)
    pool = np.stack([prior, residual, steer(clean, prior)])
    report = evaluate(raw, pool, calibration, detect, vectors)
    retry = not report['ids']
    if retry:
        pool = np.stack([attenuate(z) for z in pool])
        report = evaluate(raw, pool, calibration, detect, vectors)
    return pool[report['ids']], dict(report=report, retry=retry, sigma=sigma)