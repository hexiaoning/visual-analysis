"""Fit sharp face priors to a spatially varying camera with a noise dead zone."""
import cv2
import numpy as np

from portrait_discrete_exposure_1073 import camera, estimate


def gray(pic):
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def project(y, anchor, op, valid, weight, noise):
    """Accelerated proximal descent on excess replay error and prior deviation."""
    if y.shape != anchor.shape or valid.shape != y.shape or not (0 < weight <= 1 and 0 <= noise <= 20):
        raise ValueError("invalid projection inputs")
    mask = (valid.ravel() >= .999)
    target = y.ravel()
    initial = anchor.ravel()
    step = 1./max(1., float(np.max(op.T@mask.astype('f'))))
    z = x = initial.copy()
    for k in range(16):
        residual = (op@z-target)*mask
        excess = residual-np.clip(residual, -noise, noise)
        next_x = (z-step*(op.T@excess)+step*weight*initial)/(1+step*weight)
        next_x = np.clip(next_x, 0., 255.)
        z = next_x+(k/(k+3.))*(next_x-x)
        x = next_x
    return x.reshape(y.shape)


def register(raw, prior, op):
    """Estimate geometry error on equally blurred inputs, transport sharp pixels."""
    replay = np.clip(op@gray(prior).ravel(), 0, 255).reshape(raw.shape[:2])
    def band(z):
        return np.clip(128+2*(cv2.GaussianBlur(z, (0, 0), 1.6)-
                              cv2.GaussianBlur(z, (0, 0), 12)), 0, 255).astype('uint8')
    a, b = band(gray(raw)), band(replay)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = cv2.GaussianBlur(dis.calc(a, b, None), (0, 0), 7)
    v, u = np.indices(a.shape, dtype='f')
    scale = np.maximum(1., np.linalg.norm(flow, axis=2)/14)
    return cv2.remap(prior, u+flow[..., 0]/scale, v+flow[..., 1]/scale,
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def generate(raw, valid, priors):
    op = camera(estimate(raw, valid))
    y = gray(raw)
    pics, errors = [], []
    for prior in priors:
        registered = register(raw, prior, op)
        variants = [prior, registered]
        anchor = gray(registered)
        for weight, noise in ((.09, 2.5), (.015, 0.)):
            x = project(y, anchor, op, valid, weight, noise)
            variants.append(np.clip(np.rint(registered+(x-anchor)[..., None]), 0, 255).astype('uint8'))
        for pic in variants:
            q = pic.copy()
            q[valid < 1] = raw[valid < 1]
            pics.append(q)
            err = abs((op@gray(q).ravel()).reshape(y.shape)-y)
            errors.append(float(np.mean(err[180:400, 128:384])))
    return np.stack(pics), errors