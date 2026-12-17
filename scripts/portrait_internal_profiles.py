"""Conditional 2x detail from coarser copies of the same color observation."""
import cv2
import numpy as np

import portrait_joint_heads as joint


def _windows(gray, size):
    return np.lib.stride_tricks.sliding_window_view(gray, (size, size)).reshape(-1, size, size)


def _encode(windows):
    # The center four values describe the feature. Its surround disambiguates
    # a thin line, an edge, and a junction of the same orientation.
    flat = windows.reshape(len(windows), 16)
    zero = flat-flat.mean(1, keepdims=True)
    scale = np.sqrt(np.mean(zero**2, axis=1)+25.)
    weight = np.ones((4, 4), np.float32)
    weight[1:3, 1:3] = 2.
    values = zero*weight.ravel()/scale[:, None]
    return values/np.sqrt((values**2).sum(1, keepdims=True)+2.), scale


def examples(raw):
    """Use every sampling phase, without involving another image or face."""
    joint._side(raw)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    patches = np.concatenate([_windows(np.rot90(g, k), 8)
                              for g in (gray, gray[:, ::-1]) for k in range(4)])
    smaller = patches.reshape(-1, 4, 2, 4, 2).mean((2, 4))
    key, scale = _encode(smaller)
    middle = patches[:, 2:6, 2:6]
    fine = middle.reshape(-1, 2, 2, 2, 2)
    ac = fine-fine.mean((2, 4), keepdims=True)
    value = ac.reshape(-1, 4, 4)/scale[:, None, None]
    # Which side dominates inside the patch? Zero for symmetric edge profiles.
    centered = middle-middle.mean((1, 2), keepdims=True)
    balance = np.tanh(centered*2./scale[:, None, None]).mean((1, 2))
    return key, value, balance


def _predict(query, bank, mode):
    key, value, balance = bank
    k = 24
    for start in range(0, len(query), 128):
        block = query[start:start+128]
        squared = ((block*block).sum(1)[:, None]+(key*key).sum(1)[None, :]
                   - 2.*(block@key.T))
        ids = np.argpartition(squared, k-1, axis=1)[:, :k]
        distance = np.take_along_axis(squared, ids, 1)
        w = np.exp(-distance/(.06+distance.mean(1, keepdims=True)))
        if mode:
            shape = balance[ids]
            shape = (shape-shape.mean(1, keepdims=True))/(shape.std(1, keepdims=True)+.04)
            w *= np.exp(np.clip(mode*shape*1.7, -3., 3.))
        w /= w.sum(1, keepdims=True)
        yield np.einsum('ij,ijkl->ikl', w, value[ids])


def lift(gray, bank, mode):
    """Overlap adjacent predictions. Every 2x2 mean stays at the input value."""
    h, w = gray.shape
    pad = np.pad(gray, 2, mode='reflect')
    key, scale = _encode(_windows(pad, 4))
    detail = np.concatenate(list(_predict(key, bank, mode)))
    detail *= scale[:, None, None]
    tiles = detail.reshape(h+1, w+1, 4, 4)
    accum = np.zeros((h, w, 2, 2), np.float32)
    for dy in range(2):
        for dx in range(2):
            accum += tiles[1-dy:h+1-dy, 1-dx:w+1-dx, 2*dy:2*dy+2, 2*dx:2*dx+2]
    estimate = accum.transpose(0, 2, 1, 3).reshape(2*h, 2*w)*.25
    # Use the smooth interpolant for part of the slope, especially on flats.
    smooth = cv2.resize(gray, (2*w, 2*h), interpolation=cv2.INTER_CUBIC)
    low = smooth.reshape(h, 2, w, 2).mean((1, 3))
    slope = smooth - low.repeat(2, 0).repeat(2, 1)
    return gray.repeat(2, 0).repeat(2, 1) + (.95 if mode else .72)*estimate + .35*slope


def previews(raw):
    side = joint._side(raw)
    bank = examples(raw)
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    base = cv2.resize(raw.astype(np.float32), (side*4,)*2, interpolation=cv2.INTER_CUBIC)
    base_y = cv2.resize(y, (side*4,)*2, interpolation=cv2.INTER_CUBIC)
    camera = joint.BlockMeanCamera(128//side)
    for mode in (0, -1, 1):
        coarse = lift(y, bank, mode)
        fine = lift(coarse, bank, mode)
        color = base+(fine-base_y)[..., None]
        if side == 16:
            color = cv2.resize(color, (128, 128), interpolation=cv2.INTER_CUBIC)
        yield camera.project_smooth(raw, np.uint8(np.rint(np.clip(color, 0., 255.))))


def render(raw, restore):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    for guide in previews(raw):
        guess = restore(cv2.resize(guide, (512, 512), interpolation=cv2.INTER_CUBIC))
        if not isinstance(guess, np.ndarray) or guess.shape != (512, 512, 3) or guess.dtype != np.uint8:
            raise ValueError("Expected a 512px BGR8 restoration")
        error = float(np.mean((camera.forward(guess).astype(np.float32)-raw)**2)**.5)
        output = camera.project_smooth(raw, guess)
        if not camera.contains(raw, output):
            raise ArithmeticError("Observation mismatch")
        yield guide, output, error
