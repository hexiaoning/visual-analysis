"""Fit a dense symmetric exposure path to one observed portrait and its proposal."""
import cv2
import numpy as np

from portrait_directional_shutter_1095 import POINTS, modes


def limit(field, radius):
    length = np.linalg.norm(field, axis=2, keepdims=True)
    return field*np.minimum(1., radius/np.maximum(length, 1.e-6))


def system(error, jacobian, weight, size, damping):
    """Local damped normal equations with robust pixel weights."""
    def avg(x):
        return cv2.boxFilter(weight*x, -1, (size, size))
    x, y = jacobian.transpose(2, 0, 1)
    a, b, c = avg(x*x)+damping, avg(x*y), avg(y*y)+damping
    u, v = avg(x*error), avg(y*error)
    return np.stack((c*u-b*v, a*v-b*u), 2)/(a*c-b*b)[..., None]


def integrate(texture, origin, velocity):
    """Eight equally weighted times. Return brightness and two spatial Jacobians."""
    total = np.zeros_like(texture)
    jac = np.zeros_like(velocity)
    for t in range(-7, 8, 2):
        sample = cv2.remap(texture, origin+(t/16.)*velocity, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
        total += sample
        jac += (t/16.)*sample[..., 1:]
    return total[..., 0]/8, total[..., 1:]/8, jac/8


def solve(raw, center, valid, seed):
    """Half-resolution solver. All input and output displacements are full pixels."""
    if (raw.shape != (512, 512) or center.shape != raw.shape or valid.shape != raw.shape
            or seed.shape != (4, 2) or raw.dtype != np.uint8 or center.dtype != np.uint8
            or not np.isfinite(seed).all() or not np.isfinite(valid).all()):
        raise ValueError("invalid exposure or motion seed")
    y, x = np.indices((256, 256), dtype='f')
    grid = np.stack((x, y), 2)
    def plane(z):
        z = cv2.resize(z.astype('f'), (256, 256), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(z, (0, 0), .72)
    a, b = plane(raw), plane(center)
    texture = np.stack([b]+[cv2.Sobel(b, -1, j, 1-j, scale=.125) for j in (1, 0)], 2)
    support = cv2.erode((valid >= .999).astype('uint8'), np.ones((41, 41), 'uint8'))
    mask = support[::2, ::2]*np.clip(2.-((x-128)/88)**2-((y-145)/86)**2, 0., 1.)
    kernels = np.stack([np.exp(-((x-u/2)**2+(y-v/2)**2)/(2*25.**2)) for u, v in POINTS])
    init = np.einsum('ihw,ic->hwc', kernels, seed.astype('f'))*.5
    velocity = limit(init, 10.)*mask[..., None]
    offset = np.zeros_like(grid)
    def mse(pred):
        return float(np.sum(mask*(a-pred)**2)/max(mask.sum(), 1.))
    best = np.inf
    history = []
    for size in (39, 39, 31, 31, 25, 25, 19, 19, 15, 15, 13, 13, 11):
        pred, position, speed = integrate(texture, grid+offset, velocity)
        loss = mse(pred)
        history.append(loss)
        if loss < best:
            best = loss
            solution = offset.copy(), velocity.copy()
        error = a-pred
        weight = mask/np.sqrt(1.+(error/12.)**2)
        step = limit(system(error, position, weight, size, 1.5), .7)
        remaining = error-.65*(step*position).sum(2)
        change = limit(system(remaining, speed, weight, size, .065), 1.8)
        offset = limit(cv2.GaussianBlur(offset+.65*step, (0, 0), 2.), 2.5)*mask[..., None]
        velocity = limit(cv2.GaussianBlur(velocity+.8*change, (0, 0), 2.), 12.)*mask[..., None]
    return tuple(cv2.resize(f, (512, 512))*2 for f in solution), history


def constrain(offset, velocity, valid, bound=.18):
    """Limit the spatial derivative of either endpoint, including support edges."""
    if (offset.shape != (512, 512, 2) or velocity.shape != offset.shape
            or valid.shape != offset.shape[:2] or not 0 < bound < 1
            or not all(np.isfinite(a).all() for a in (offset, velocity, valid))):
        raise ValueError("invalid endpoint constraint")
    distance = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    mask = np.minimum(1., distance/32.)[..., None]
    u, v = (cv2.GaussianBlur(f, (0, 0), 12.)*mask for f in (offset, velocity))
    # The same scale preserves the time ordering across the whole face.
    def slope(f):
        return np.sqrt(sum(np.max(np.sum(np.diff(f, axis=i)**2, axis=2)) for i in (0, 1)))
    scale = min(1., bound/max(.001, slope(u-.375*v), slope(u+.375*v)))
    return u*scale, v*scale


def generate(raw, center, valid, bank, *, constrained=True):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or
            center.shape != raw.shape or center.dtype != np.uint8):
        raise ValueError("expected aligned BGR8 images")
    a, b = [cv2.cvtColor(z, cv2.COLOR_BGR2GRAY) for z in (raw, center)]
    axes = modes(a, bank)
    y, x = np.indices(a.shape, dtype='f')
    grid = np.stack((x, y), 2)
    frames, logs = [center], []
    for axis in axes:
        (offset, velocity), history = solve(a, b, valid, axis)
        if constrained:
            offset, velocity = constrain(offset, velocity, valid)
        logs.append(history)
        for t in (-.375, -.125, .125, .375):
            moved = cv2.remap(center, grid+offset+t*velocity, None, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
            frames.append(moved)
    return np.stack(frames), np.asarray(logs)