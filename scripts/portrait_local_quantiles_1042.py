"""Single-image, patch-conditioned predictions of exposure detail."""
import cv2
import numpy as np

SIZE = 16
STEP = 8


def luminance(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected BGR8 aligned crop")
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def patches(plane):
    windows = np.lib.stride_tricks.sliding_window_view(plane, (SIZE, SIZE))
    return np.ascontiguousarray(windows[::STEP, ::STEP].reshape(-1, SIZE*SIZE))


def fold(values):
    if values.shape != (63*63, SIZE*SIZE) or not np.isfinite(values).all():
        raise ValueError("expected 63 by 63 patches")
    h = np.sin(np.pi*(np.arange(SIZE)+.5)/SIZE)**2
    window = np.outer(h, h).astype('f')
    data = values.reshape(63, 63, SIZE, SIZE) * window
    result = np.zeros((512, 512), 'f')
    weights = np.zeros_like(result)
    for i in range(2):
        for j in range(2):
            block = data[i::2, j::2]
            tile = block.transpose(0, 2, 1, 3).reshape(len(block)*SIZE, block.shape[1]*SIZE)
            area = np.s_[i*STEP:i*STEP+tile.shape[0], j*STEP:j*STEP+tile.shape[1]]
            result[area] += tile
            weights[area] += np.tile(window, block.shape[:2])
    return result/weights


def detail(y):
    return y - cv2.GaussianBlur(y, (0, 0), 9.)


def design(raw, prior):
    a, b = (patches(detail(luminance(p))) for p in (raw, prior))
    scale = np.sqrt(16. + .5 * (a*a+b*b).mean(1, keepdims=True))
    u, v = a/scale, b/scale
    small = np.stack([u, v], 1).reshape(-1, 2, 8, 2, 8, 2).mean((3, 5)).reshape(len(a), -1)
    aa, bb, ab = [(x*y).mean(1, keepdims=True) for x, y in ((u,u), (v,v), (u,v))]
    combined = np.concatenate([small, small*(aa-bb), small*ab, aa, bb, ab], axis=1)
    return combined, scale, a, b


def ordered_targets(ref, a, b):
    """Order whole reference patches along two axes, not individual pixels."""
    if ref.shape != (4, *a.shape) or a.shape != b.shape or a.ndim != 2:
        raise ValueError("expected four equal sets of reference patches")
    # For each spatial location, use the variants nearest each source in
    # phase, then the extremes of local contrast in the recorded exposure.
    avg = ref.mean(0)
    centered = ref - avg
    def endpoint(axis):
        scores = np.sum(centered*axis, axis=-1)
        index = np.argmax(scores, axis=0)
        # Average exact ties so that time reversal cannot change the label.
        mask = (scores == scores[index, np.arange(len(index))])[..., None]
        return (ref * mask).sum(0)/mask.sum(0).astype('f')
    return np.stack([avg, endpoint(a-b), endpoint(b-a), endpoint(a), endpoint(-a)], 1)


def statistics(raw, prior, refs, valid):
    if valid.shape != raw.shape[:2]:
        raise ValueError("invalid support")
    x, scale, a, b = design(raw, prior)
    target = ordered_targets(np.stack([patches(detail(luminance(q))) for q in refs]), a, b)
    good = patches(valid).min(1) >= .999
    region = np.zeros((63, 63), bool)
    region[12:55, 9:54] = True
    good &= region.ravel()
    if good.sum() < 64:
        raise ValueError("not enough observed patches")
    x = x[good]
    y = (target[good] / scale[good, None]).reshape(len(x), -1)
    return cv2.gemm(x,x,1.,None,0.,flags=cv2.GEMM_1_T), cv2.gemm(x,y,1.,None,0.,flags=cv2.GEMM_1_T), len(x)


def fit(samples):
    total = list(samples)
    if len(total) < 2:
        raise ValueError("at least two records needed")
    xx, xy, count = (np.sum(items, axis=0, dtype=np.float64) for items in zip(*total))
    return np.linalg.solve(xx + np.eye(len(xx))*.018*count, xy).astype('f')


def generate(raw, prior, weights):
    x, scale, _, _ = design(raw, prior)
    if weights.shape != (x.shape[1], 5*SIZE*SIZE) or not np.isfinite(weights).all():
        raise ValueError("invalid patch model")
    predictions = cv2.gemm(x, weights, 1., None, 0.).reshape(len(x), 5, -1)
    y = luminance(prior)
    tone = cv2.GaussianBlur(raw.astype('f')-prior, (0, 0), 16.)
    base = prior + .6*tone
    result = [prior]
    for j in range(5):
        p = fold(predictions[:, j]*scale)
        # Retain fine texture common to the prior; cap amplification of
        # low-contrast patches to avoid fitting noise in flat areas.
        edge = detail(y)
        energy = lambda z: cv2.GaussianBlur(z*z, (0, 0), 7.)
        gain = np.clip(np.sqrt((energy(edge)+4)/(energy(p)+4)), .6, 1.65)
        delta = p*gain - edge
        fine = delta - cv2.GaussianBlur(delta, (0, 0), 1.1)
        change = .85*delta - .6*fine
        result.append(np.clip(np.rint(base+change[..., None]), 0, 255).astype(np.uint8))
    return np.stack(result)


def refine(prior, prediction):
    """Keep broad predicted structure and reintroduce coherent fine edges."""
    base, hypo = luminance(prior), luminance(prediction)
    if np.array_equal(prior, prediction):
        return prediction.copy()

    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    output = prediction.astype('f')
    for sigma in (1., 2.5, 5.):
        u, v = blur(base, sigma), blur(hypo, sigma)
        x, y = base-u, hypo-v
        aa, bb, ab = (blur(t, 5.) for t in (x*x, y*y, x*y))
        agreement = np.clip(ab/np.sqrt((aa+.25)*(bb+.25)), 0., 1.)
        gain = np.clip(np.sqrt((aa+.15)/(bb+.15)), 1., 2.)
        # Avoid copying phase from unrelated or reversed edges.
        support = agreement * np.clip((aa-bb)/(aa+.25), 0., 1.)
        delta = (gain-1.)*y + support*(x-gain*y)
        output += delta[..., None]
        base, hypo = u, v
    return np.clip(np.rint(output), 0, 255).astype(np.uint8)