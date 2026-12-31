"""Fit local filters to distinct sharp-frame changes in paired exposure sequences."""
import cv2
import numpy as np

# Aligned eye, nose and mouth windows in a 192-pixel crop.
REGIONS = ((72, 88), (120, 88), (96, 112), (96, 140))
RADIUS = 4
MODES = 7


def design(gray):
    if gray.shape != (192, 192) or gray.dtype != np.float32 or not np.isfinite(gray).all():
        raise ValueError("Expected finite 192px float luminance")
    pad = np.pad(gray, RADIUS, mode="reflect")
    blocks = np.lib.stride_tricks.sliding_window_view(pad, (9, 9))
    return blocks - gray[..., None, None]


def masks():
    y, x = np.indices((192, 192), dtype=np.float32)
    fields = np.stack([np.exp(-.5*(((x-u)/18)**2+((y-v)/13)**2)) for u, v in REGIONS])
    return fields / np.maximum(fields.sum(0), .65)


def moments(gray, frames):
    """Sort frames by local horizontal, vertical and contrast changes, independently."""
    if frames.shape != (4, 192, 192) or not np.isfinite(frames).all():
        raise ValueError("Expected four finite reference frames")
    blocks = design(gray)
    dy, dx = np.gradient(cv2.GaussianBlur(gray, (0, 0), 1.))
    axes = np.stack([dx, dy, gray-cv2.GaussianBlur(gray, (0, 0), 2.)])
    grams, cross = [], []
    for u, v in REGIONS:
        area = np.s_[v-15:v+15, u-20:u+20]
        x = blocks[area].reshape(-1, 81).astype('d')
        y = (frames-gray)[:, area[0], area[1]].reshape(4, -1).astype('d')
        # Discard uniform exposure changes, which a zero-sum filter cannot model.
        y -= y.mean(1, keepdims=True)
        signs = axes[:, area[0], area[1]].reshape(3, -1) @ y.T
        changes = []
        for scores in signs:
            lo, hi = scores.min(), scores.max()
            changes.extend([y[scores == lo].mean(0), y[scores == hi].mean(0)])
        grams.append(x.T @ x)
        cross.append(x.T @ np.stack([y.mean(0), *changes]).T)
    return np.stack(grams), np.stack(cross)


def fit(grams, cross, penalty=.1):
    if (grams.shape != (4, 81, 81) or cross.shape != (4, 81, MODES)
            or not np.isfinite(grams).all() or not np.isfinite(cross).all()
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Invalid local moments or ridge penalty")
    scale = np.maximum(1., np.trace(grams, axis1=1, axis2=2)/81)
    return np.linalg.solve(grams + (scale*penalty)[:, None, None]*np.eye(81), cross)


def render(raw, prior, weights, mode, strength=1.):
    """Blend local corrections and only the high-frequency part of the sharp prior."""
    if (any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (raw, prior))
            or weights.shape != (4, 81, MODES) or not np.isfinite(weights).all()
            or not 0 <= mode < MODES or not 0 <= strength <= 3):
        raise ValueError("Invalid aligned inputs, mode or strength")
    small = cv2.resize(raw, (192, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small.astype('f'), cv2.COLOR_BGR2GRAY)
    delta = np.zeros_like(gray)
    for mask, coefficients in zip(masks(), weights[:, :, mode]):
        kernel = coefficients.reshape(9, 9).copy()
        kernel[4, 4] -= kernel.sum()
        delta += mask*cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT101)
    offset = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_CUBIC)
    base = cv2.GaussianBlur(raw.astype('f'), (0, 0), 1.25)
    detail = prior.astype('f') - cv2.GaussianBlur(prior.astype('f'), (0, 0), 1.35)
    return np.clip(np.rint(base+strength*offset[..., None]+detail), 0, 255).astype('uint8')
def constrained_detail(base, guide, budget=.035):
    """Bound the change in each measured gradient direction before quantization.

    Solve for the largest blend in each overlapping region. Check actual
    uint8 measurements too, since feathering and rounding alter the bound.
    """
    if (any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (base, guide))
            or not 0 < budget < 1):
        raise ValueError("Expected 512px BGR8 images and budget between zero and one")
    fields = masks()
    fields = np.stack([cv2.resize(field, (512, 512)) for field in fields])
    regions = [(128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160)]

    def vectors(pic):
        y = cv2.cvtColor(pic.astype('f'), cv2.COLOR_BGR2GRAY)
        low = cv2.GaussianBlur(y, (15, 15), 1.6)
        grad = np.stack([cv2.Sobel(low, -1, j, 1-j) for j in (0, 1)], 2)
        return [grad[y:y+88, x:x+w].ravel().astype('d') for x, y, w in regions]

    source = vectors(base)
    ratios = []
    for a, b in zip(source, vectors(guide)):
        norm = np.linalg.norm(a)
        if norm < 1.e-6:
            ratios.append(0.)
            continue
        # Candidate = (1-t)*a + t*b. Its perpendicular component must
        # be below tan(theta) times its component along a.
        parallel = a @ b / norm
        residual = np.linalg.norm(b-parallel*a/norm)
        tangent = np.sqrt(budget*(2-budget))/(1-budget)
        ratios.append(norm/max(norm, norm-parallel+residual/tangent))
    field = np.einsum('n,nhw->hw', np.float32(ratios), fields)
    difference = (guide.astype('f')-base)*field[..., None]
    for step in (1., .8, .6, .4, .2):
        proposal = np.clip(np.rint(base+step*difference), 0, 255).astype('uint8')
        ok = True
        for a, b in zip(source, vectors(proposal)):
            norm = np.linalg.norm(a)*np.linalg.norm(b)
            if (norm == 0 and not np.array_equal(a, b)) or a @ b < (1-budget)*norm:
                ok = False
                break
        if ok:
            return proposal
    return base.copy()
