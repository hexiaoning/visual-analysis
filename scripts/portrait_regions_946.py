"""Sample regional registration uncertainty for one aligned 16px observation."""
import cv2
import numpy as np

from portrait_shared_observation_942 import project


def fields():
    """Smoothly join local motions while keeping the exterior fixed."""
    y, x = np.mgrid[:512, :512].astype('f')
    masks = []
    for u, v, w, h in [(192, 232, 76, 57), (320, 232, 76, 57),
                       (256, 311, 64, 53), (256, 378, 100, 56)]:
        r = ((x-u)/w)**2+((y-v)/h)**2
        masks.append(np.clip(1.6-r, 0., 1.))
    masks = np.stack(masks)
    masks /= masks.sum(0).clip(1.)
    return np.stack((x, y), -1), masks


def distribution(anchor, code):
    """Approximate a discrete likelihood of dx,dy per feature from block contrast."""
    x = anchor.astype('f')
    target = code.astype('f')*8.+3.5
    positions = np.arange(-10, 11, 2)
    shifts = np.stack(np.meshgrid(positions, positions), -1).reshape(-1, 2)
    table = cv2.integral(x)
    logits = []
    for u, v in [(6, 7), (10, 7), (8, 10), (8, 12)]:
        rows = np.arange(v-2, v+3)*32
        cols = np.arange(u-2, u+3)*32
        blocks = table[rows[None, :, None]+shifts[:, 1, None, None],
                       cols[None, None, :]+shifts[:, 0, None, None]]
        pred = np.diff(np.diff(blocks, axis=1), axis=2)/1024
        truth = target[v-2:v+2, u-2:u+2]
        # Profile out constant brightness and limit the impact of occlusions.
        delta = pred-truth
        delta -= np.median(delta, (1, 2), keepdims=True)
        loss = np.log1p((delta/10.)**2).sum((1, 2))
        logits.append(-.65*loss-.5*(shifts**2).sum(1)/36.)
    weight = np.exp(logits-np.max(logits, axis=1, keepdims=True))
    return shifts, weight/weight.sum(1, keepdims=True)


def generate(anchor, code, samples=12):
    """Return center, mode, posterior mean and stratified alternative geometries."""
    if (anchor.shape != (512, 512) or anchor.dtype != np.uint8 or
            code.shape != (16, 16) or code.dtype != np.uint8 or code.max() > 31
            or type(samples) is not int or not 1 <= samples <= 64):
        raise ValueError("Expected 512px bytes, 16px five-bit codes and 1..64 samples")
    shifts, prob = distribution(anchor, code)
    rng = np.random.default_rng(946)
    # Interleave quantiles independently so features need not move in lockstep.
    sampled = []
    for p in prob:
        q = (rng.permutation(samples)+.5)/samples
        sampled.append(shifts[np.searchsorted(p.cumsum(), q)])
    motion = np.concatenate([np.zeros((1, 4, 2)), shifts[prob.argmax(1)][None],
                             (prob@shifts)[None], np.stack(sampled, 1)]).astype('f')
    grid, masks = fields()
    pictures = []
    for offset in motion:
        flow = (masks.reshape(4, -1).T@offset).reshape(512, 512, 2)
        candidate = cv2.remap(anchor, grid+flow, None, cv2.INTER_CUBIC)
        pictures.append(project(code, 32, candidate))
    return np.stack(pictures), motion


def calibrate(offsets, observed):
    """Robust systematic shift from separate calibration pairs, in source pixels."""
    if (offsets.shape != observed.shape or offsets.ndim != 3 or offsets.shape[1:] != (4, 2)
            or len(offsets) < 8 or not np.isfinite([offsets, observed]).all()):
        raise ValueError("Expected matching batches of at least eight landmark shifts")
    residual = observed.astype('f')-offsets.astype('f')
    return np.clip(np.median(residual, axis=0), -4., 4.)


def adjusted(anchor, code, bias):
    """Apply an offline calibration to the conditional mean before replay."""
    if (bias.shape != (4, 2) or not np.isfinite(bias).all() or np.max(abs(bias)) > 4
            or anchor.shape != (512, 512) or anchor.dtype != np.uint8 or
            code.shape != (16, 16) or code.dtype != np.uint8 or code.max() > 31):
        raise ValueError("Invalid calibration or observation")
    shifts, prob = distribution(anchor, code)
    motion = np.clip(prob@shifts+bias, -10., 10.).astype('f')
    grid, masks = fields()
    flow = (masks.reshape(4, -1).T@motion).reshape(512, 512, 2)
    result = cv2.remap(anchor, grid+flow, None, cv2.INTER_CUBIC)
    return project(code, 32, result)
