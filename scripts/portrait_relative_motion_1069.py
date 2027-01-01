"""Estimate differential motion within one face during a continuous exposure."""
import cv2
import numpy as np

from portrait_line_motion_1064 import path
from portrait_native_alignment_1068 import candidates


def field(raw):
    """Resolve local line signs against a robust global direction."""
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    centers = [(u, v) for v in (190, 238, 290, 340, 390) for u in (185, 256, 327)]
    obs = np.array([path(y[v-96:v+96, u-128:u+128]) for u, v in centers])
    vec = obs[:, :2]
    unit = vec/np.linalg.norm(vec, axis=1, keepdims=True)
    rel = np.maximum(obs[:, 2], .001)
    anchor = unit[np.argmax(np.abs(unit@unit.T)@rel)]
    vec = vec*np.where(unit@anchor < 0, -1, 1)[:, None]
    median = np.median(vec, axis=0)
    weights = rel/(1+(np.linalg.norm(vec-median, axis=1)/8)**2)
    v, u = np.indices((64, 64), dtype='f')*8+3.5
    dist = np.stack([(u-x)**2+(v-y0)**2 for x, y0 in centers])
    w = weights[:, None, None]*np.exp(-dist/(2*52**2))
    local = np.einsum('khw,kc->hwc', w, vec)/w.sum(axis=0)[..., None]
    return cv2.resize(local.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)


def sample(pic, motion, t):
    v, u = np.indices(pic.shape[:2], dtype='f')
    t = np.float32(t)
    return cv2.remap(pic, u-t*motion[..., 0], v-t*motion[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sequence(raw, start, flow):
    """Fit a shared latent image to a seven-sample spatially varying shutter."""
    if flow.shape != (512, 512, 2) or not np.isfinite(flow).all():
        raise ValueError("invalid flow")
    times = np.arange(-3, 4)/6
    x = start.astype('f')
    y = raw.astype('f')
    for _ in range(5):
        error = y-sum(sample(x, flow, t) for t in times)/7
        update = sum(sample(error, flow, -t) for t in times)/7
        x = np.clip(x+.85*update+.04*cv2.Laplacian(x, -1), 0., 255.)
    replay = sum(sample(x, flow, t) for t in times)/7
    # Remove the common translation, keeping differential eye and mouth motion.
    relative = flow-flow[210:388, 149:363].mean(axis=(0, 1))
    pics = [sample(x, relative, t) for t in (0., -.5, .5)]
    return np.rint(pics).astype('uint8'), float(np.mean(abs(replay-y)))


def generate(frame, affine):
    a = candidates(frame, affine)
    raw = a[0]
    flow = field(raw)
    output = [raw, raw if len(a) == 1 else a[2]]
    errors = []
    for scale in (.75, 1., 1.35):
        pics, error = sequence(raw, output[1], flow*scale)
        output.extend(pics)
        errors.append(error)
    return np.stack(output), errors