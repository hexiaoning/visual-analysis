"""Propose distinct sharp faces for a single aligned RGB8 area-average crop.

fit() is for offline calibration only. predict() takes one BGR image and
local model weights. Outputs are hypotheses under this particular camera.
"""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shutter_detail import different
from portrait_texture_alignment import descriptors


def _basis(gray, bank, indices):
    pad = cv2.copyMakeBorder(gray, 3, 3, 3, 3, cv2.BORDER_REFLECT_101)
    patches = np.lib.stride_tricks.sliding_window_view(pad, (7, 7))[indices].reshape(-1, 49)
    centered = patches - patches[:, 24:25]
    neighbors = centered[:, [16, 17, 18, 23, 25, 30, 31, 32]]
    contrast = np.sqrt(np.mean(neighbors ** 2, axis=1, keepdims=True) + 16.)
    p = np.clip(centered / contrast, -4., 4.)
    return np.concatenate((p, np.tanh(p @ bank)), axis=1), contrast


def fit(samples):
    """Learn a regularized four-child luminance predictor for each octave."""
    samples = tuple(samples)
    if not samples or any(p.dtype != np.uint8 or p.shape != (512, 512) for p in samples):
        raise ValueError("Expected 512px uint8 grayscale samples")
    rng = np.random.default_rng(680)
    offsets = np.mgrid[-3:4, -3:4].reshape(2, -1)
    window = np.exp(-np.sum(offsets * offsets, axis=0) / 5.)
    bank = window[:, None] * rng.standard_normal((49, 384))
    bank = np.float32(bank / np.linalg.norm(bank, axis=0))
    result = {'bank': bank}
    for size in (32, 64, 128, 256):
        xx = np.zeros((433, 433), float)
        xy = np.zeros((433, 4), float)
        for image in samples:
            hi = cv2.resize(image, (2 * size,) * 2, interpolation=cv2.INTER_AREA)
            lo = cv2.resize(hi, (size,) * 2, interpolation=cv2.INTER_AREA)
            indices = tuple(rng.integers(2, size - 2, (2, 240)))
            x, contrast = _basis(np.rint(lo), bank, indices)
            y = hi.reshape(size, 2, size, 2).transpose(0, 2, 1, 3)[indices].reshape(-1, 4)
            y = (y - y.mean(1, keepdims=True)) / contrast
            xx += x.T @ x
            xy += x.T @ y
        result[str(size)] = np.float32(np.linalg.solve(xx + np.eye(len(xx)) * 3., xy))
    return result


def _validate(raw, weights):
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8
            or raw.shape not in ((32, 32, 3), (64, 64, 3))):
        raise ValueError("Expected a 32px or 64px square uint8 BGR observation")
    for key in ('bank', '32', '64', '128', '256'):
        shape = (49, 384) if key == 'bank' else (433, 4)
        if key not in weights or weights[key].shape != shape or not np.isfinite(weights[key]).all():
            raise ValueError("Missing or invalid subpixel filters")


def _guide(raw, weights, amount):
    current = raw.astype(np.float32)
    while len(current) < 512:
        n = len(current)
        gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        rows = []
        # Limit the feature matrix to sixteen rows on devices with shared RAM.
        for i in range(0, n, 16):
            basis, contrast = _basis(gray, weights['bank'], np.s_[i:i+16, :])
            rows.append((basis @ weights[str(n)]) * contrast)
        delta = np.vstack(rows).reshape(n, n, 2, 2).transpose(0, 2, 1, 3).reshape(2*n, 2*n)
        up = cv2.resize(current, (2*n, 2*n), interpolation=cv2.INTER_CUBIC)
        target = gray.repeat(2, 0).repeat(2, 1) + amount * delta
        correction = target - cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        current = np.clip(up + correction[:, :, None], 0, 255)
    return np.rint(current).astype(np.uint8)


def choose(pics, costs):
    """Keep distinct alternatives and allow a better supported single guide."""
    def clarity(p):
        return float(descriptors(p)[4].std())

    level = clarity(pics[0])
    chosen = [0]
    supported = set()
    for i in sorted((3, 4), key=lambda j: costs[j]):
        if costs[i] ** 2 > 2 * costs[0] ** 2 or clarity(pics[i]) < .88 * level:
            continue
        supported.add(i)
        if all(different(pics[i], pics[j]) and different(pics[j], pics[i]) for j in chosen):
            chosen.append(i)
    if len(chosen) == 1 and 3 in supported and costs[3] < costs[0]:
        return [3]
    return chosen


def predict(raw, weights, decode):
    """Return (id, face, pre-projection RMS error) using an image-to-image decoder."""
    _validate(raw, weights)
    camera = BlockMeanCamera(512 // len(raw))
    guides = {0: cv2.resize(raw, (512, 512), interpolation=cv2.INTER_CUBIC),
              3: _guide(raw, weights, 1.), 4: cv2.flip(_guide(raw, weights, 1.33), 1)}
    pics, costs = {}, {}
    for i, guide in guides.items():
        pic = decode(guide)
        if not isinstance(pic, np.ndarray) or pic.shape != guide.shape or pic.dtype != np.uint8:
            raise ValueError("Invalid face decoder result")
        if i == 4:
            pic = cv2.flip(pic, 1)
        costs[i] = float(np.mean((np.float32(camera.forward(pic)) - raw) ** 2) ** .5)
        pics[i] = camera.project_smooth(raw, pic)
        if not camera.contains(raw, pics[i]):
            raise ArithmeticError("Individual candidate failed replay")
    return [(i, pics[i], costs[i]) for i in choose(pics, costs)]


def local_runner(model_path, weights, *, cpu=False):
    """Reuse the local GFPGAN sessions across images and fall back on GPU failure."""
    from portrait_style_feedback import split_runner

    state = None

    def run(raw):
        nonlocal state
        _validate(raw, weights)
        devices = ('CPU',) if cpu or (state and state[0] == 'CPU') else ('GPU', 'CPU')
        for device in devices:
            try:
                if state is None or state[0] != device:
                    state = (device, *split_runner(model_path, device))
                _, encode, decode, hardware = state
                return predict(raw, weights, lambda image: decode(encode(image))), hardware
            except RuntimeError:
                if device == 'CPU':
                    raise
                state = None

    return run
