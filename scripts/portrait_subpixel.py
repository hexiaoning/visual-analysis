"""Draw and render alternative high-frequency fields for one observed portrait."""
import cv2
import numpy as np

import portrait_conditional_flow as flow
import portrait_joint_heads as joint


def fields(raw, seed):
    side = joint._side(raw)
    low = (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)-127.)/56.
    def total(x):
        return cv2.boxFilter(x, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    fine = low - total(low)/total(np.ones_like(low))
    y, x = (np.indices((side, side), dtype=np.float32)+.5)*(2./side)-1.
    condition = np.stack((low, 3.*fine, x, y, np.full_like(y, side/8.-3.)))
    noise = np.random.default_rng(seed).standard_normal((8, 3, side, side), dtype=np.float32)
    # Pair each realization with its opposite, as in the local training loss.
    inputs = np.empty((16, 8, side, side), np.float32)
    inputs[:, :5] = condition
    inputs[:8, 5:] = noise
    inputs[8:, 5:] = -noise
    return inputs


def drafts(raw, predict, seed=641):
    side = joint._side(raw)
    z = np.asarray(predict(fields(raw, seed)), dtype=np.float32)
    if z.shape != (16, 16, side, side) or not np.isfinite(z).all():
        raise ValueError("Invalid subpixel model output")
    z = z - z.mean(1, keepdims=True)
    change = z.reshape(16, 4, 4, side, side).transpose(0, 3, 1, 4, 2).reshape(16, side*4, side*4)
    camera = joint.BlockMeanCamera(128//side)
    base = cv2.resize(raw.astype(np.float32), (4*side,)*2, interpolation=cv2.INTER_CUBIC)
    for field in change:
        im = base + 24.*field[..., None]
        if side == 16:
            im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_CUBIC)
        yield camera.project_smooth(raw, np.uint8(np.rint(np.clip(im, 0., 255.))))


def render(raw, predict, restore, *, count=3, seed=641):
    """Select drafts before expensive decoding. Preserve pre-projection costs."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    pool = list(drafts(raw, predict, seed))
    ids = flow.choose(flow.distances(pool), count)
    for i in ids:
        guide = cv2.resize(pool[i], (512, 512), interpolation=cv2.INTER_CUBIC)
        face = restore(guide)
        if not isinstance(face, np.ndarray) or face.shape != guide.shape or face.dtype != np.uint8:
            raise ValueError("Invalid full-resolution prediction")
        cost = float(np.sqrt(np.mean((camera.forward(face).astype(np.float32)-raw)**2)))
        result = camera.project_smooth(raw, face)
        if not camera.contains(raw, result):
            raise ArithmeticError("Replay mismatch")
        yield i, pool[i], result, cost
