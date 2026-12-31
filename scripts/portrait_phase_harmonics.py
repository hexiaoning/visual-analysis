"""Estimate missing Fourier components from phase-coupled spatial harmonics."""
import numpy as np

N = 32
WIN = np.outer(np.hanning(N), np.hanning(N)).astype('f')
F = np.rint(np.fft.fftfreq(N)*N).astype(int)
Y, X = np.meshgrid(F, F, indexing='ij')
R = np.rint(np.hypot(X, Y)).astype(int)
INDEX = np.argsort(R.ravel())
START = np.r_[0, np.flatnonzero(np.diff(R.ravel()[INDEX]))+1]


def spectrum(patches):
    dc = (patches*WIN).sum((-2, -1), keepdims=True)/WIN.sum()
    return np.fft.fft2((patches-dc)*WIN).astype('complex64')


def predictors(z):
    # Split a frequency into three lower components whose sum is exactly k.
    def component(k, n):
        return np.sign(k)*((np.abs(k)+n)//3)
    low = [z[:, component(Y, n), component(X, n)] for n in range(3)]
    yy, xx = Y//2, X//2
    def scale(t):
        return t/np.sqrt(100.+np.abs(t)**2)
    def third(steps):
        a, b, c = steps
        return (a*scale(b)*scale(c)+b*scale(a)*scale(c)+c*scale(a)*scale(b))/3
    split = [z[:, yy, xx], z[:, Y-yy, X-xx]]
    half = (split[0]*scale(split[1])+split[1]*scale(split[0]))*.5
    alt = [z[:, component(Y, n), component(X, (n+1)%3)] for n in range(3)]
    return np.stack((z, third(low), third(alt), half), -1)


def moments(patches):
    if patches.ndim != 4 or patches.shape[1:] != (5, N, N):
        raise ValueError("Expected a blur and four associated sharp patches")
    z = spectrum(patches)
    t = z[:, 1:].mean(1)
    m = np.concatenate((predictors(z[:, 0]), t[..., None]), -1)
    g = np.einsum('bhwi,bhwj->hwij', m.conj(), m).real.astype('d')
    g[..., -1, -1] = (np.abs(z[:, 1:])**2).mean(1).sum(0)
    return np.add.reduceat(g.reshape(-1, 5, 5)[INDEX], START, axis=0)


def train(stats, linear=False):
    if stats.shape != (R.max()+1, 5, 5) or not np.isfinite(stats).all():
        raise ValueError("Invalid spectral statistics")
    n = 1 if linear else 4
    cov = stats[:, :n, :n]
    reg = .01*np.diagonal(cov, axis1=1, axis2=2)+1.
    w = np.linalg.solve(cov+reg[:, :, None]*np.eye(n), stats[:, :n, 4:5])[..., 0]
    power = np.einsum('bi,bij,bj->b', w, cov, w)
    gain = np.sqrt(stats[:, 4, 4]/np.maximum(power, 1.)).clip(1., 6.)
    return np.pad(w, ((0, 0), (0, 4-n))), gain


def reconstruct(image, stats):
    import cv2
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected BGR bytes")
    src = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    h, w = src.shape
    x = np.pad(src, N, mode='reflect')
    coords = np.mgrid[0:h+N:16, 0:w+N:16].reshape(2, -1).T
    patches = np.lib.stride_tricks.sliding_window_view(x, (N, N))
    norm = np.zeros_like(x)
    total = np.zeros((6, *x.shape), 'f')
    weights = []
    for linear in (True, False):
        fit, gain = train(stats, linear)
        for amount in (0., .5, 1.):
            weights.append((fit*(1+amount*(gain[:, None]-1)))[R])
    weights = np.stack(weights).astype('f')
    for j in range(0, len(coords), 48):
        group = coords[j:j+48]
        z = spectrum(patches[tuple(group.T)])
        est = np.einsum('bhwi,thwi->bthw', predictors(z), weights)
        dz = (est-z[:, None])*np.clip((R-1)/2., 0, 1).astype('f')
        residual = np.fft.ifft2(dz).real
        for (v, u), change in zip(group, residual):
            total[:, v:v+N, u:u+N] += change*WIN
            norm[v:v+N, u:u+N] += WIN**2
    delta = total[:, N:-N, N:-N]/norm[N:-N, N:-N]
    return np.clip(np.rint(image+delta[..., None]), 0, 255).astype('uint8')
