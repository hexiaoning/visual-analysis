"""Estimate a nonparametric exposure kernel from isolated edge projections."""
import cv2
import numpy as np


def profiles(y, valid):
    """Sample monotone edge transitions along local normals, centered by mass."""
    z = cv2.GaussianBlur(y, (0, 0), 2.)
    a, b = [cv2.Sobel(z, -1, i, 1-i, scale=.125) for i in (1, 0)]
    mag = np.hypot(a, b)
    ok = cv2.erode(valid.astype('f'), np.ones((35, 35), 'uint8'),
                   borderType=cv2.BORDER_CONSTANT, borderValue=0) > .999
    v, u = np.where(ok & (mag > 1.5) & (mag == cv2.dilate(mag, np.ones((5, 5), 'uint8'))))
    n = np.stack([a[v, u], b[v, u]], 1)/mag[v, u, None]
    if len(n) == 0:
        return n, np.empty((0, 25))
    t = np.arange(-12.5, 13., dtype='f')
    lines = []
    for shift in (-2., 0., 2.):
        x = u[:, None]+n[:, :1]*t-shift*n[:, 1:]
        h = v[:, None]+n[:, 1:]*t+shift*n[:, :1]
        lines.append(cv2.remap(y, x.astype('f'), h.astype('f'), cv2.INTER_LINEAR))
    g = np.diff(np.mean(lines, axis=0))
    pos = np.maximum(g, 0.)
    mass = pos.sum(1)
    p = pos/(mass[:, None]+1.e-6)
    abscissa = np.arange(-12., 13.)
    center = p@abscissa
    keep = ((mass > 25) & (g.sum(1) > .88*mass) & (abs(center) < 3.)
            & (p[:, :3].sum(1)+p[:, -3:].sum(1) < .12))
    hist = [np.interp(abscissa+c, abscissa, r) for r, c in zip(p[keep], center[keep])]
    return n[keep], np.asarray(hist).reshape(-1, 25)


def reconstruct(n, hist):
    """Fit a positive unit-mass PSF with forward and backward projection."""
    v, u = np.mgrid[-9:10, -9:10]
    prior = np.exp(-.5*(v*v+u*u)/2.25)
    prior /= prior.sum()
    if len(n) < 6:
        return prior
    bins = np.rint(np.arctan2(n[:, 1], n[:, 0])*12/np.pi).astype(int) % 24
    dirs, obs = [], []
    for k in np.unique(bins):
        p = hist[bins == k]
        m = np.median(p, axis=0)
        if m.sum() > .25:
            dirs.append([np.cos(k*np.pi/12), np.sin(k*np.pi/12)])
            obs.append(m/m.sum())
    if len(dirs) < 3:
        return prior
    locations = np.array(dirs)@np.stack([u.ravel(), v.ravel()])
    basis = np.maximum(1-abs(locations[:, None]-np.arange(-12., 13.)[None, :, None]), 0)
    matrix = basis.reshape(-1, u.size)
    weights = .8*prior.ravel()+.2/u.size
    target = np.ravel(obs)
    for _ in range(32):
        estimate = matrix@weights
        weights *= matrix.T@np.minimum(target/(estimate+1.e-7), 6.)
        weights = .995*weights/(weights.sum()+1.e-12)+.005*prior.ravel()
    return (weights/weights.sum()).reshape(u.shape)


def recover(y, kernel, strength):
    """Regularized frequency inversion with reflected padding."""
    ext = cv2.copyMakeBorder(y, 32, 32, 32, 32, cv2.BORDER_REFLECT_101)
    psf = np.zeros_like(ext)
    psf[:19, :19] = kernel
    h = np.fft.rfft2(np.roll(psf, (-9, -9), (0, 1)))
    residual = (1-h)*h.conj()/(abs(h)**2+strength)
    return np.fft.irfft2(np.fft.rfft2(ext)*residual, s=ext.shape,
                         axes=(0, 1))[32:-32, 32:-32].astype('f')


def pool(n, p, full):
    """Rebin full resolution edge profiles on the half resolution lattice."""
    directions, hist = full
    t = np.arange(-12., 13.)
    resample = np.maximum(1-abs(t[:, None]*.5-t[None]), 0.)
    return np.vstack((n, directions)), np.vstack((p, hist@resample))


def generate(raw, valid, *, multiscale=False):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or valid.shape != raw.shape[:2]
            or not np.isfinite(valid).all()):
        raise ValueError("expected supported 512px BGR8")
    y = cv2.cvtColor(raw.astype('f'), cv2.COLOR_BGR2GRAY)
    mask = (valid >= .999).astype('uint8')
    alpha = np.minimum(1., cv2.distanceTransform(mask, cv2.DIST_L2, 5)/36.)
    views, info = [], []
    full = profiles(y, mask) if multiscale else None
    for size in (256, 512):
        gray = cv2.resize(y, (size, size), interpolation=cv2.INTER_AREA)
        live = cv2.resize(mask.astype('f'), gray.shape, interpolation=cv2.INTER_AREA)
        n, p = full if multiscale and size == 512 else profiles(gray, live)
        if multiscale and size == 256:
            n, p = pool(n, p, full)
        kernel = reconstruct(n, p)
        info.append(dict(size=size, edges=len(n), kernel=kernel.tolist()))
        for psf in (kernel, kernel[::-1, ::-1]):
            for value in (.12, .022):
                delta = cv2.resize(recover(gray, psf, value), y.shape, interpolation=cv2.INTER_CUBIC)
                change = (alpha*np.clip(delta, -42., 42.))[..., None]
                views.append(np.rint(raw+change).clip(0, 255).astype('uint8'))
    return np.stack(views), info