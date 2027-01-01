"""Fit learned displacement modes to local edge spread in a single exposure."""
import cv2
import numpy as np

from portrait_direction_952 import estimate
from portrait_flow_956 import warp
from portrait_motion_filter_955 import restore


def basis(trajectories):
    if (trajectories.ndim != 3 or trajectories.shape[1:] != (4, 512)
            or not len(trajectories) or not np.isfinite(trajectories).all()):
        raise ValueError("Expected finite 16x16 displacement pairs")
    a = trajectories.reshape(-1, 16, 16, 2).astype(float)
    a -= a[:, 5:13, 4:12].mean((1, 2), keepdims=True)
    roi = a[:, 4:14, 3:13].reshape(len(a), -1)
    _, v = np.linalg.eigh(roi.T@roi)
    weights = roi@v[:, -6:]
    weights /= np.maximum(1.e-8, np.linalg.norm(weights, axis=0))
    return ((weights.T@a.reshape(len(a), -1))/np.sqrt(len(a))).reshape(6, 16, 16, 2)


def solve(design, variance, initial):
    """Robust quadratic projection fit with multiple starts for the sign ambiguity."""
    if (design.ndim != 2 or design.shape[1] != 8 or variance.shape != (len(design),)
            or initial.shape != (2,) or (variance < 0).any()
            or not all(np.isfinite(q).all() for q in (design, variance, initial))):
        raise ValueError("Invalid projection data")
    if len(design) < 48 or not np.any(variance):
        return np.zeros(8)
    ridge = np.array([.002, .002]+[.035]*6)
    best, cost = np.zeros(8), np.inf
    for start in (initial, np.array([2., 0.]), np.array([0., 2.]), np.array([2., -2.])):
        v = np.r_[start, np.zeros(6)]
        for _ in range(18):
            q = design@v
            err = q*q-variance
            loss = np.sqrt(4.+err*err)
            score = loss.mean()+.5*np.dot(v*ridge, v)
            if score < cost:
                best, cost = v.copy(), score
            jac = design*(2.*q[:, None])
            w = jac.T/(len(q)*loss)
            v -= .65*np.linalg.solve(w@jac+np.diag(ridge), w@err+ridge*v)
    return best


def field(source, motion, modes):
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype('f')

    def gradient(scale):
        sm = cv2.GaussianBlur(gray, (0, 0), scale)
        return np.stack([cv2.Sobel(sm, -1, i, 1-i, scale=.125) for i in (1, 0)], 2)

    a, b = gradient(1.), gradient(5.)
    u, v = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    valid = ((v > 1.25) & (u >= .98*cv2.dilate(u, np.ones((3, 3), np.uint8)))
             & ((a*b).sum(2) > .95*u*v))
    y, x = np.nonzero(valid[116:450, 80:432])
    y, x = y+116, x+80
    if len(x) < 48:
        return np.zeros((16, 16, 2), 'f')
    normals = b[y, x]/v[y, x, None]
    ratio = (u[y, x]/v[y, x])**2
    isotropic = min(3., np.linalg.eigvalsh(estimate(gray))[0])
    variance = np.clip(24./np.maximum(.3, ratio-1.)-1.-isotropic, 0., 49.)
    projected = []
    for m in modes:
        local = cv2.resize(m, (512, 512), interpolation=cv2.INTER_CUBIC)[y, x]
        projected.append((local*normals).sum(1))
    params = solve(np.column_stack([normals, *projected]), variance, motion[:2])
    delta = np.tensordot(params[2:], modes, axes=1)
    return np.clip(1.5*delta, -10., 10.).astype('f')


def candidates(source, model):
    images, motion, rms = restore(source, model)
    delta = field(source, motion, model['modes'])
    base = images[3]
    return np.stack([source, images[1], warp(base, -delta), base, warp(base, delta)]), motion, rms


def select(fit, sharp, distinct):
    """Test both ends against each other even if neither is far from the center."""
    valid = [j for j in (2, 4) if fit[j] >= .55 and sharp[j] >= .9*sharp[3]]
    keep = [3]
    for j in valid:
        if all(distinct(j, k) for k in keep):
            keep.append(j)
    if len(keep) == 1 and len(valid) == 2 and distinct(2, 4):
        return valid
    return keep