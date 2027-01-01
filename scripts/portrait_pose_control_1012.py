"""Independent alignment for reference checks. Never use paired landmarks to render."""
import cv2
import numpy as np

from portrait_curve_warp_1006 import landmarks
from restore_portrait_set import ANCHORS


def maps(points, local=True):
    """Align the eye axis, then translate nose and mouth as intact regions."""
    p = landmarks(points)
    start = ANCHORS[:2].mean(0)
    end = p[:2].mean(0)
    a = ANCHORS[1]-ANCHORS[0]
    b = p[1]-p[0]
    if not 40 < np.linalg.norm(b) < 220:
        raise ValueError("Implausible eye span")
    u = (a@b)/(a@a)
    v = (a[0]*b[1]-a[1]*b[0])/(a@a)
    linear = np.array([[u, -v], [v, u]], 'f')
    y, x = np.indices((512, 512), dtype='f')
    grid = np.stack([x, y], -1)
    coords = (grid-start)@linear.T+end
    if not local:
        return coords
    # No relative displacement inside the lips or either eye is estimated.
    src = np.stack((p[2], p[3:].mean(0)))
    dst = np.stack((ANCHORS[2], ANCHORS[3:].mean(0)))
    delta = src-((dst-start)@linear.T+end)
    delta *= np.minimum(1., 22.*np.hypot(u, v)/np.maximum(
        1., np.linalg.norm(delta, axis=1, keepdims=True)))
    centers = np.vstack([ANCHORS[:2], dst])
    k = np.exp(-((centers[:, None]-centers[None])**2).sum(-1)/(2*40.**2))
    weights = np.linalg.solve(k+.03*np.eye(4), np.vstack([np.zeros((2, 2)), delta]))
    field = np.zeros_like(grid)
    for (cx, cy), w in zip(centers, weights.astype('f')):
        field += np.exp(-((x-cx)**2+(y-cy)**2)/(2*40.**2))[..., None]*w
    slope = np.hypot(*[np.linalg.norm(np.diff(field, axis=i), axis=2).max() for i in (0, 1)])
    return coords+field*np.float32(min(1., .72*np.hypot(u, v)/max(.001, slope)))


def align(image, support, points, local=True):
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8 or
            support.shape != (512, 512) or not np.isfinite(support).all()):
        raise ValueError("Expected aligned BGR8 face and observed support")
    coords = maps(points, local)
    a = cv2.remap(image, coords, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.erode((support == 1).astype('uint8'), np.ones((5, 5), 'uint8'),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.remap(mask, coords, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return a, valid


WINDOWS = ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160))


def describe(pic, valid):
    from portrait_conditional_detail import pyramid
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    g = cv2.GaussianBlur(y, (15, 15), 1.6)
    grad = np.stack([cv2.Sobel(g, -1, j, 1-j) for j in (0, 1)], -1)
    mask = cv2.erode((valid == 1).astype('uint8'), np.ones((25, 25), 'uint8'))
    return grad, np.stack(pyramid(pic), -1), mask.astype(bool)


def compare(a, b):
    from portrait_detail_gate import detail_gate
    grad, layers, mask = a
    other, target, valid = b
    both = mask & valid
    detail = np.zeros_like(both)
    shifts = np.zeros(9)
    for x, y, w in WINDOWS:
        area = np.s_[y:y+88, x:x+w]
        keep = both[area]
        if not keep.any():
            return None
        detail[area] = keep
        u = grad[area][keep].ravel()
        u = u/max(float(np.linalg.norm(u)), 1.e-8)
        for j, (dx, dy) in enumerate((x, y) for x in (0, -2, 2) for y in (0, -2, 2)):
            v = other[y-dy:y+88-dy, x-dx:x+w-dx][keep].ravel()
            shifts[j] += float(u@v)/max(float(np.linalg.norm(v)), 1.e-8)*.25
    p, q = layers[detail], target[detail]
    aa, bb = (p*p).sum(0), (q*q).sum(0)
    score = 2*(p*q).sum(0)/(aa+bb+1.e-6)
    energy = np.sqrt(aa/(bb+1.e-6))
    return dict(g=float(shifts.min()), score=score.tolist(), energy=energy.tolist(),
                detail=bool(detail_gate(score[:, None], energy[:, None])[0]),
                pixels=int(detail.sum()))


def translated(a, b, radius=16):
    """Diagnostic only. Compare after a bounded translation per observed part.

    Choose the translation by coarse gradients. Test nine fine offsets around
    that shift, without searching by reference detail agreement.
    """
    if type(radius) is not int or not 0 <= radius <= 24:
        raise ValueError("Expected integer search radius up to 24")
    from portrait_detail_gate import detail_gate
    grad, layers, mask = a
    other, target, valid = b
    smooth = [cv2.GaussianBlur(g, (13, 13), 2.5) for g in (grad, other)]
    mean = np.zeros(9)
    occupied = np.zeros_like(mask)
    offsets, left, right = [], [], []
    for x, y, w in WINDOWS:
        area = np.s_[y:y+88, x:x+w]
        patch = smooth[1][area]*valid[area][..., None]
        box = np.s_[y-radius:y+88+radius, x-radius:x+w+radius]
        search = smooth[0][box]*mask[box][..., None]
        corr = cv2.matchTemplate(search, patch, cv2.TM_CCORR_NORMED)
        yy, xx = np.indices(corr.shape)-radius
        pos = np.unravel_index(np.argmax(corr-.0002*(yy*yy+xx*xx)), corr.shape)
        dx, dy = int(xx[pos]), int(yy[pos])
        offsets.append([dx, dy])
        crop = np.s_[y+dy:y+88+dy, x+dx:x+w+dx]
        keep = valid[area] & mask[crop]
        if keep.mean() < .5:
            return None
        u = grad[crop][keep].ravel()
        u = u/max(float(np.linalg.norm(u)), 1.e-8)
        for j, (sx, sy) in enumerate((i, k) for i in (0, -2, 2) for k in (0, -2, 2)):
            v = other[y-sy:y+88-sy, x-sx:x+w-sx][keep].ravel()
            mean[j] += float(u@v)/max(float(np.linalg.norm(v)), 1.e-8)*.25
        keep &= ~occupied[area]
        occupied[area] |= keep
        left.append(layers[crop][keep])
        right.append(target[area][keep])
    p, q = np.concatenate(left), np.concatenate(right)
    aa, bb = (p*p).sum(0), (q*q).sum(0)
    score = 2*(p*q).sum(0)/(aa+bb+1.e-6)
    energy = np.sqrt(aa/(bb+1.e-6))
    return dict(g=float(mean.min()), score=score.tolist(), energy=energy.tolist(),
                detail=bool(detail_gate(score[:, None], energy[:, None])[0]),
                pixels=len(p), offsets=offsets)