"""Reference-only position sensitivity. Never used to generate or select a candidate."""
import cv2
import numpy as np


def gradient(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (15, 15), 1.6)
    return np.stack([cv2.Sobel(smooth, -1, j, 1-j) for j in (0, 1)], 2)


def response(source, target):
    """Correlation surfaces for every independent translation within +/-12 px."""
    a, b = gradient(source), gradient(target)
    stack = []
    for x, y, w in ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160)):
        window = b[y-14:y+102, x-14:x+w+14]
        patch = a[y:y+88, x:x+w]
        surface = cv2.matchTemplate(window, patch, cv2.TM_CCORR_NORMED)
        stack.append([surface[j:j+25, i:i+25] for j in (0, 2, 4) for i in (0, 2, 4)])
    return np.array(stack).reshape(4, 9, 625)


def bounds(maps):
    if maps.shape != (4, 9, 625) or not np.isfinite(maps).all():
        raise ValueError("Invalid response maps")
    common = maps.mean(0).min(0)
    per_part = maps.min(1)
    # Any independent choice is at least as flexible as a common translation.
    # Max of min <= min of max. Also upper-bound min by the average.
    lower = max(float(common.max()), float(per_part.max(1).mean()))
    upper = min(float(maps.max(2).mean(0).min()), float(maps.mean(1).max(1).mean()))
    # A simplex-weighted score upper-bounds the least favorable offset.
    # The four maximizations are independent given a common offset weighting.
    flat = maps.astype(float).transpose(1, 0, 2).reshape(9, -1)
    log_weights = np.zeros(9)
    for step in range(96):
        w = np.exp(log_weights-log_weights.max())
        w /= w.sum()
        ids = (w@flat).reshape(4, 625).argmax(1)
        achieved = flat[:, ids+625*np.arange(4)].mean(1)
        upper = min(upper, float(w@achieved))
        lower = max(lower, float(achieved.min()))
        if upper < .55 or lower >= .55:
            break
        log_weights -= 18.*achieved/np.sqrt(step+1)
    return [float(common[312]), float(common.max()), lower, upper]