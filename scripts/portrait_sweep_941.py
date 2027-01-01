"""Single-exposure local regression for detail and residual motion hypotheses."""
import cv2
import numpy as np


def _mean(x, w):
    return cv2.boxFilter(x, -1, (w, w))


def _gray(x):
    if x.dtype != np.uint8 or x.shape != (448, 448):
        raise ValueError("Expected a 448x448 8-bit observation")
    return x.astype('f')


def features(image, step):
    x = _gray(image)
    def gradients(y):
        return [cv2.Sobel(y, -1, i, 1-i, scale=.125) for i in (1, 0)]

    def moments(y, w):
        dx, dy = gradients(y)
        a, b, c = [_mean(v, w) for v in (dx*dx, dy*dy, dx*dy)]
        power = a+b
        return power, (a-b)/(power+.12), 2.*c/(power+.12)

    a, u, v = moments(cv2.GaussianBlur(x, (5, 5), .72), 13)
    b, j, k = moments(cv2.GaussianBlur(x, (17, 17), 2.6), 19)
    width = np.sqrt((b+.015)/(a+.035))
    orient = np.rint(np.arctan2(v, u)*4/np.pi).astype(int) % 8
    bins = orient+8*(np.digitize(width, [.43, .63, .79])+4*(u*u+v*v > .42))
    fields = [np.log1p(a), np.log1p(b), u, v, j, k, width, u*u+v*v, x/128.]
    local = []
    for f in fields:
        local.extend([_mean(f, w)[::8, ::8] for w in (25, 65, 119)])
    y, z = np.mgrid[-1:1:56j, -1:1:56j].astype('f')
    local += [y, z, y*y, z*z, y*z]
    context = np.stack(local, -1)
    detail = []
    for r in (1, 2, 4, 7, 12):
        pad = np.pad(x, r, mode='reflect')

        def diff(dx, dy):
            return pad[r+dy:r+dy+448:step, r+dx:r+dx+448:step]-x[::step, ::step]

        for dx, dy in ((r, 0), (0, r), (r, r), (r, -r)):
            detail.append(.5*(diff(dx, dy)+diff(-dx, -dy)))
    return bins[::step, ::step], np.stack(detail, -1), context


def velocity_target(flow):
    """Remove common translation. Use two latent directions so reversal is immaterial."""
    if flow.shape != (4, 56, 56, 2) or not np.isfinite(flow).all():
        raise ValueError("Expected four finite flow grids")
    span = (flow[-1]-flow[0])*.5
    center = span[12:44, 12:44].mean((0, 1))
    residual = span-center
    direction = center/max(.5, np.linalg.norm(center))
    target = residual[..., :, None]*direction
    return np.clip(target, -8., 8.).reshape(56, 56, 4)


def accumulate(stats, groups, x, y):
    for key in np.unique(groups):
        valid = groups == key
        p = x[valid].astype(float)
        target = y[valid].reshape(len(p), -1)
        stats[key, :, :20] += p.T@p
        stats[key, :, 20:] += p.T@target


def fit_detail(stats):
    regularizer = np.eye(20)*np.maximum(10., stats[:, 0, 0]*.025)[:, None, None]
    return np.linalg.solve(stats[:, :, :20]+regularizer, stats[:, :, 20:])[:, :, 0].astype('f')


def apply_detail(x, bins, features, weights):
    result = np.zeros_like(x, dtype='f')
    for b in np.unique(bins):
        valid = bins == b
        result[valid] = features[valid]@weights[b]
    limit = 1.8*np.sqrt(_mean((x.astype('f')-_mean(x.astype('f'), 9))**2, 11)+1.)
    return np.clip(result, -limit, limit)


def design(features, mean, std):
    x = ((features-mean)/np.maximum(std, .01)).clip(-4., 4.)
    u, v = np.triu_indices(x.shape[-1])
    return np.concatenate([np.ones_like(x[..., :1]), x, x[..., u]*x[..., v]], -1)


def fit_motion(context, targets):
    mean, std = context.mean(0), context.std(0)
    x = design(context, mean, std).astype(float)
    w = np.linalg.solve(x.T@x+.08*len(x)*np.eye(x.shape[1]), x.T@targets)
    return mean, std, w.astype('f')


def motion(context, mean, std, weights):
    local = design(context, mean, std)@weights
    out = cv2.resize(local, (448, 448), interpolation=cv2.INTER_CUBIC)
    return out-out[96:352, 96:352].mean((0, 1))


def candidates(frame, model):
    if frame.dtype != np.uint8 or frame.shape != (448, 448, 3):
        raise ValueError("Expected BGR8 448x448")
    x = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bins, detail, context = features(x, 1)
    delta = apply_detail(x, bins, detail, model["w"])
    field = motion(context, model["mean"], model["std"], model["weights"])
    field = field.reshape(448, 448, 2, 2)
    grid = np.indices(x.shape, dtype='f')[::-1].transpose(1, 2, 0)
    views = [np.rint(frame+gain*delta[..., None]).clip(0, 255).astype(np.uint8)
             for gain in (1., 1.8)]
    # Sample opposite temporal orders for each of three motion axes.
    for angle in np.arange(3)*np.pi/3:
        direction = np.array([np.cos(angle), np.sin(angle)], 'f')
        flow = field@direction
        flow -= flow[112:336, 112:336].mean((0, 1))
        scale = np.sqrt((flow[112:336, 112:336]**2).mean())
        for radius in (1., 3.):
            shift = (flow*radius/max(.35, scale)).clip(-10., 10.)
            for sign in (-1., 1.):
                views.append(cv2.remap(views[1], grid+sign*shift, None,
                                       cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
    return views, field


def choose(fit, sharp, different):
    f, s = np.asarray(fit), np.asarray(sharp)
    if (f.shape != (15,) or s.shape != f.shape or not np.isfinite([f, s]).all()
            or (s < 0).any()):
        raise ValueError("Expected measurements for fourteen views and input")
    ids = []
    for k in sorted(range(14), key=lambda j: -f[j]*min(s[j], 1.35*s[-1])):
        if f[k] < .75 or s[k] < 1.05*s[-1] or s[k] == 0:
            continue
        if all(different(k, j) for j in ids):
            ids.append(k)
        if len(ids) == 2:
            break
    return ids
