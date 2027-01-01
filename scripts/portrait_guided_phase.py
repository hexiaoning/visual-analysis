"""Register generated detail and limit its influence using local Fourier phase."""
import cv2
import numpy as np


def _check(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8 portraits")


def _y(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')


def follow(observation, generated):
    """Use broad facial gradients to estimate a smooth, reversible sampling field."""
    for image in (observation, generated):
        _check(image)

    def structure(image):
        x = _y(image)
        band = cv2.GaussianBlur(x, (0, 0), 3)-cv2.GaussianBlur(x, (0, 0), 14)
        power = cv2.boxFilter(band*band, -1, (39, 39))
        return np.clip(128+45*band/np.sqrt(4+power), 0, 255).astype('uint8')

    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, .5, 4, 41, 4, 7, 1.5, 0)

    a, b = structure(observation), structure(generated)
    forward, reverse = flow(a, b), flow(b, a)
    grid = np.indices(a.shape, dtype='f')[::-1].transpose(1, 2, 0).copy()
    loop = forward+cv2.remap(reverse, grid+forward, None, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    quality = 1./(1.+(loop*loop).sum(2)/9.+(forward*forward).sum(2)/256.)
    move = cv2.GaussianBlur(forward*quality[..., None], (0, 0), 6.)
    return cv2.remap(generated, grid+move, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def combine(observation, aligned, *, strength=.5):
    """Blend overlapping patches. Keep DC and protect observed edge phase."""
    for image in (observation, aligned):
        _check(image)
    if not 0 <= strength <= 1:
        raise ValueError("Strength outside unit interval")
    n, step = 48, 16
    win = np.outer(np.hanning(n), np.hanning(n)).astype('f')
    radius = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n))
    ramp = (1.-np.exp(-(radius/.084)**2)).astype('f')

    def spectrum(image):
        y = np.pad(_y(image), step, mode='edge')
        patches = np.lib.stride_tricks.sliding_window_view(y, (n, n))[::step, ::step]
        patches = patches-(patches*win).sum((-2, -1), keepdims=True)/win.sum()
        return np.fft.rfft2(patches*win).astype('complex64')

    a, b = spectrum(observation), spectrum(aligned)
    u, v = abs(a), abs(b)
    noise = np.linalg.norm(win)*2
    agreement = (a.real*b.real+a.imag*b.imag)/np.maximum(1.e-5, u*v)
    # Let aligned detail fill weak frequencies, but resist opposite-phase edges.
    known = u*u/(u*u+noise*noise)
    weight = strength*ramp*(1.-known*(1.-np.clip(agreement, 0., 1.)))
    boost = np.clip((v-u)/(u+noise), 0., .7)
    delta = weight*(b-a)+(1.-weight)*a*boost*ramp
    samples = np.fft.irfft2(delta, s=(n, n), axes=(-2, -1)).astype('f')
    accum = np.zeros((512+2*step,)*2, 'f')
    denom = np.zeros_like(accum)
    for i, row in enumerate(samples):
        for j, patch in enumerate(row):
            area = np.s_[i*step:i*step+n, j*step:j*step+n]
            accum[area] += patch*win
            denom[area] += win*win
    roi = np.s_[step:-step, step:-step]
    change = (accum[roi]/denom[roi]).clip(-64., 64.)
    return np.rint(observation+change[..., None]).clip(0, 255).astype('uint8')


def edge_strength(image):
    """Average fine contrast supported by edges coherent at a wider scale."""
    _check(image)
    y = _y(image)[168:432, 112:400]

    def gradient(sigma):
        a = cv2.GaussianBlur(y, (0, 0), sigma)
        return [cv2.Sobel(a, -1, j, 1-j, scale=.125) for j in (1, 0)]

    def avg(a):
        return cv2.boxFilter(a, -1, (13, 13))

    u, v = gradient(1.)
    x, z = gradient(3.)
    xx, xz, zz = avg(x*x), avg(x*z), avg(z*z)
    coherence = cv2.magnitude(xx-zz, 2*xz)/(xx+zz+.1)
    projected = np.maximum(0., avg(u*x+v*z))/np.sqrt(xx+zz+.1)
    return float(np.mean(coherence*projected))


def replay(image, observation):
    """Estimate a Gaussian replay on raw luminance without learned reference data."""
    for pic in (image, observation):
        _check(pic)
    x, y = _y(image), _y(observation)
    region = np.s_[180:418, 128:384]
    def error(s):
        r = x if s == 0. else cv2.GaussianBlur(x, (0, 0), s)
        return float(np.sqrt(np.mean(np.square(r[region]-y[region]))))
    err, sigma = min((error(s), s) for s in (0., 1., 2., 3., 4., 6., 8., 12.))
    return (image.copy() if sigma == 0. else cv2.GaussianBlur(image, (0, 0), sigma)), sigma, err

def rank_supported(pictures, fit, distinct, *, prefer_clarity=True):
    """Choose no more than two; expose uncalibrated, separate measurements."""
    scores = np.asarray(fit, dtype=float)
    if (scores.shape != (len(pictures),) or not len(pictures)
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Need a unit fit per proposal")
    edges = np.array([edge_strength(pic) for pic in pictures])
    return select_edges(edges, scores, distinct, prefer_clarity=prefer_clarity)


def select_edges(edges, scores, distinct, *, prefer_clarity=True):
    """Rerank cached measurements using an optional relative sharpness floor."""
    edges, scores = np.asarray(edges, float), np.asarray(scores, float)
    if (edges.ndim != 1 or not edges.size or edges.shape != scores.shape
            or not np.isfinite([edges, scores]).all() or np.any(edges < 0)
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid edge or fit measurements")
    floor = .9*edges[scores >= .75].max(initial=0.) if prefer_clarity else 0.
    quality = edges*scores**(1 if prefer_clarity else 2)
    order = np.argsort(-quality, kind='stable').tolist()
    keep = []
    for j in order:
        if scores[j] >= .75 and edges[j] > 0 and edges[j] >= floor and all(distinct(j, k) for k in keep):
            keep.append(j)
        if len(keep) == 2:
            break
    return keep, edges.tolist(), order
