"""Transport the dominant joint appearance mode of four single-frame predictions."""
import cv2
import numpy as np

from portrait_echo_1008 import fit
from portrait_motion_modes_1017 import deform


def principal(fields):
    a = np.asarray(fields, dtype='f')
    if a.shape != (4, 64, 64, 2) or not np.isfinite(a).all():
        raise ValueError('Expected four finite flow fields')
    a = a-a.mean(0)
    a -= a[:, 22:52, 16:48].mean((1, 2), keepdims=True)
    x = a[:, 22:52, 16:48].reshape(4, -1)
    val, u = np.linalg.eigh(x@x.T)
    if val[-1] <= 1.e-5:
        return np.zeros_like(a[0]), np.zeros(4, 'f')
    vec = u[:, -1]
    coeff = vec/np.max(abs(vec))
    field = np.tensordot(coeff, a, axes=1)/(coeff@coeff)
    return field, coeff


def modes(pics):
    stack = np.stack(pics)
    if stack.shape != (4, 512, 512, 3) or stack.dtype != np.uint8:
        raise ValueError('Expected four aligned BGR8 predictions')
    center = np.rint(stack.mean(0)).astype('uint8')
    def small(pic):
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
        return cv2.resize(y, (256, 256), interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    src = small(center)
    fields = [2.*cv2.resize(dis.calc(src, small(pic), None), (64, 64),
                            interpolation=cv2.INTER_AREA) for pic in pics]
    field, coeff = principal(fields)
    f = cv2.resize(cv2.GaussianBlur(field, (5, 5), 1.), (512, 512))
    # Remove motion before projecting the remaining changes onto the same axis.
    delta = np.zeros_like(center, dtype='f')
    for c, pic in zip(coeff, pics):
        delta += c*(deform(pic, c*f).astype('f')-center)
    return center, f, delta/max(1., coeff@coeff)


def propose(raw, prior, pics):
    center, f, delta = modes(pics)
    rec = fit(raw, center)
    w = np.asarray(rec['weights'])
    if len(w):
        offsets = np.asarray(rec['path'])
        variance = np.average((offsets-np.average(offsets, weights=w, axis=0))**2,
                              weights=w, axis=0).sum()
    else:
        variance = 0.
    y, x = np.indices((512, 512), dtype='f')
    mask = np.clip(np.minimum.reduce((x-64., 448.-x, y-92., 474.-y))/72., 0., 1.)[..., None]
    scale = np.sqrt(np.mean(f[180:416, 128:384]**2))
    gain = min(2., np.sqrt(variance+.01)/max(1., scale))
    f *= mask*gain
    slope = np.hypot(*[np.linalg.norm(np.diff(f, axis=k), axis=2).max() for k in (0, 1)])
    f *= min(1., .55/max(slope, .001))
    change = mask*np.clip(delta*gain, -28., 28.)
    def render(sign):
        x = np.clip(np.rint(center.astype('f')+sign*change), 0., 255.).astype('uint8')
        return deform(x, -sign*f)
    return [prior, center, render(-1.), render(1.)]

def transfer(prior, center):
    """Keep fine prior structure and admit coherent lower-frequency corrections."""
    from portrait_part_assignment_1025 import unsupported_texture

    if unsupported_texture(prior, center) > 1.:
        return prior.copy()
    a, b = [cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f') for pic in (prior, center)]
    def band(z):
        return cv2.GaussianBlur(z, (0, 0), 2.)-cv2.GaussianBlur(z, (0, 0), 10.)
    u, v = band(a), band(b)
    def avg(x):
        return cv2.boxFilter(x, -1, (31, 31))
    corr = avg(u*v)/np.sqrt((avg(u*u)+1.)*(avg(v*v)+1.))
    support = np.clip(2.*corr-.5, 0., 1.)
    y, x = np.indices(a.shape, dtype='f')
    mask = np.clip(np.minimum.reduce([x-80., 432.-x, y-112., 464.-y])/48., 0., 1.)
    delta = mask*support*np.clip(v-u, -24., 24.)
    return np.clip(np.rint(prior.astype('f')+delta[..., None]), 0, 255).astype('uint8')


def refine(raw, pics, calibration, detect):
    """Use the center as a correction, never count its texture as another appearance."""
    from portrait_phase_ensemble_1026 import local_detail, unsupported_texture
    from portrait_reference_gate_1031 import filter_pool
    from portrait_guided_phase import edge_strength

    prior, center, left, right = pics
    updated = transfer(prior, center)
    pool = [prior, updated, left, right]
    rec = filter_pool(raw, pool, calibration, detect)
    detail = local_detail(prior)
    def safe(j):
        return (rec['good'][j] and rec['det'][j] >= .32
                and min(rec['eye'][j], rec['train'][j]) >= .55
                and unsupported_texture(prior, pool[j]) <= 1.
                and np.all(local_detail(pool[j]) >= .9*detail))
    first = 1 if (safe(1) and rec['eye'][1] > rec['eye'][0]
                  and rec['train'][1] >= rec['train'][0]-.01) else 0
    ids = [first] if first or 0 in rec['ids'] else []
    for j in (2, 3):
        if safe(j) and all([i, j] in rec['links'] for i in ids):
            ids.append(j)
    return pool, dict(rec, ids=ids, edge=[float(edge_strength(p)) for p in pool])