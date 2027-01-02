"""Fit a weak-perspective facial motion field to unsigned edge widths."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix


def surface(x, y):
    """Relative front depth of a smooth head with a protruding nose."""
    head = np.exp(-.5*((x/135.)**2+(y/178.)**2))
    nose = np.exp(-.5*((x/29.)**2+((y-28.)/42.)**2))
    return head+.28*nose-.75


def motion(x, y, p):
    tx, ty, yaw, pitch, roll, zoom = p
    z = surface(x, y)
    return np.stack([tx+yaw*z+(zoom*x-roll*y)/128.,
                     ty+pitch*z+(zoom*y+roll*x)/128.], -1)


def observations(gray, support):
    """Use derivative profiles at distinct face contours, retaining position."""
    y, x = np.indices(gray.shape, dtype='f')
    keep = cv2.erode((support >= .999).astype('uint8'), np.ones((45, 45), 'uint8'))
    zone = ((x-256)/165.)**2+((y-283)/150.)**2 < 1.
    samples = []
    for sigma in (1.8, 4.):
        z = cv2.GaussianBlur(gray, (0, 0), sigma)
        dx, dy = [cv2.Sobel(z, -1, i, 1-i, scale=.125) for i in (1, 0)]
        g = np.hypot(dx, dy)
        v, u = np.where((keep > 0) & zone & (g > .5) &
                        (g == cv2.dilate(g, np.ones((7, 7), 'uint8'))))
        if not len(u):
            continue
        nx, ny = [a[v, u, None]/g[v, u, None] for a in (dx, dy)]
        t = np.arange(-19., 20., dtype='f')
        q = cv2.remap(gray, u[:, None].astype('f')+nx*t, v[:, None].astype('f')+ny*t,
                      cv2.INTER_LINEAR)
        q = cv2.GaussianBlur(q, (7, 1), 1.)
        slope = np.diff(q)
        mass = np.maximum(slope, 0.)
        total = mass.sum(1)
        w = mass/(total[:, None]+.001)
        cdf = np.cumsum(w, 1)
        # Central sixty percent of a linear transition estimates shutter span.
        span = ((cdf > .2) & (cdf < .8)).sum(1)/.6
        width = np.sqrt(np.maximum(span**2-4.5**2, 0.))
        ok = (slope.sum(1) > .7*total) & (total > 14.) & (span < 33.)
        ok &= abs(w@(t[1:]-.5)) < 5.
        samples.append(np.column_stack((u-256, v-283, nx, ny, width))[ok])
    return np.concatenate(samples) if samples else np.empty((0, 5))


def fit(samples, *, conservative=False):
    """Robust multi-start regression for absolute projected velocity."""
    if samples.ndim != 2 or samples.shape[1] != 5 or not np.isfinite(samples).all():
        raise ValueError("expected finite edge samples")
    if len(samples) < 8:
        return np.zeros((2, 6))
    x, y, nx, ny, length = samples.T
    z = surface(x, y)
    a = np.column_stack((nx, ny, nx*z, ny*z, (ny*x-nx*y)/128., (nx*x+ny*y)/128.))
    if conservative:
        length = np.sqrt(np.maximum(length**2-8.**2, 0.))
    scale = np.array([16., 16., 24., 24., 12., 7.])
    penalty = np.diag(.10*len(x)/scale**2)
    if conservative:
        penalty *= 10.
    starts = np.random.default_rng(1105).normal(size=(96, 6))*scale
    def solve(p):
        for _ in range(12):
            proj = a@p
            err = abs(proj)-length
            w = 1./np.sqrt(1.+(err/3.)**2)
            if conservative:
                w *= np.where(err > 0, 1.6, .4)
            signed = np.where(proj < 0, -length, length)
            p = np.linalg.solve((a.T*w)@a+penalty, a.T@(w*signed))
            p = np.clip(p, -scale, scale)
        e = abs(a@p)-length
        rho = np.sqrt(9.+e*e)-3.
        if conservative:
            rho *= np.where(e > 0, 1.6, .4)
        cost = np.sum(rho)+.5*p@penalty@p
        return float(cost), p
    fits = sorted(map(solve, starts), key=lambda r:r[0])
    best = fits[0][1]
    def separation(p):
        return min(np.linalg.norm((best-s*p)/scale) for s in (-1, 1))
    other = next((p for _, p in fits if separation(p) > .45), best*.65)
    return np.stack([best, other])


def shutter(field):
    """Bilinear observation matrix. Its transpose scatters residuals exactly."""
    if field.ndim != 3 or field.shape[-1] != 2 or not np.isfinite(field).all():
        raise ValueError("expected finite flow")
    h, w = field.shape[:2]
    y, x = np.indices((h, w), dtype='f')
    indices, weights = [], []
    for t in np.arange(-3, 4)/6:
        a = np.clip(x+float(t)*field[..., 0], 0, w-1)
        b = np.clip(y+float(t)*field[..., 1], 0, h-1)
        u, v = a.astype('i'), b.astype('i')
        for j in (0, 1):
            for i in (0, 1):
                indices.append(np.minimum(v+j, h-1)*w+np.minimum(u+i, w-1))
                weights.append(((1-abs(a-u-i))*(1-abs(b-v-j))/7).astype('f'))
    op = csr_matrix((np.stack(weights, -1).ravel(), np.stack(indices, -1).ravel(),
                     np.arange(h*w+1, dtype='i')*28), shape=(h*w, h*w))
    op.sum_duplicates()
    op.eliminate_zeros()
    return op


def generate(raw, valid, *, rotation=True, conservative=False):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or
            valid.shape != (512, 512) or not np.isfinite(valid).all()):
        raise ValueError("expected supported aligned BGR8")
    gray = cv2.cvtColor(raw.astype('f'), cv2.COLOR_BGR2GRAY)
    samples = observations(gray, valid)
    params = fit(samples, conservative=conservative)
    y, x = np.indices(gray.shape, dtype='f')
    support = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    alpha = np.minimum(1., support/40.)*np.clip(2.-((x-256)/161)**2-((y-283)/158)**2, 0., 1.)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).ravel()
    pics, losses = [], []
    for p in params:
        flow = motion(x-256, y-283, p.astype('f'))
        if not rotation:
            flow[:] = flow[205:395, 160:352].mean((0, 1))
        op = shutter(cv2.resize(flow, (256, 256))*.5)
        adj = op.T.tocsr()
        norm = np.maximum(adj@np.ones_like(small), .1)
        z = small.copy()
        errors = []
        for step in range(14):
            e = small-op@z
            errors.append(float(np.sqrt(np.mean(e*e))))
            z += .92*(adj@e)/norm+.045*(small-z)
            z = np.clip(z, small-38., small+38.)
        losses.append(errors)
        delta = cv2.resize((z-small).reshape(256, 256), gray.shape, interpolation=cv2.INTER_CUBIC)
        center = raw.astype('f')+delta[..., None]
        rel = flow-flow[205:395, 160:352].mean((0, 1))
        for t in (-.5, -.17, .17, .5):
            pic = cv2.remap(center, x+t*rel[..., 0], y+t*rel[..., 1],
                            cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            result = raw+alpha[..., None]*(pic-raw)
            pics.append(np.rint(result).clip(0, 255).astype('uint8'))
    return np.stack(pics), dict(params=params.tolist(), errors=losses, edges=len(samples))