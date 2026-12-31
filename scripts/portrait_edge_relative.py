"""Edge-relative local regressions learned from four real short exposures."""
import cv2
import numpy as np

RADII = (1, 2, 4, 8, 14)
DIM = 5*len(RADII)+1
CLASSES = 12


def gray(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8 input")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def features(image, selection):
    """Rotate the stencil to the local edge normal. Sample both sides."""
    x = gray(image)
    gy, gx = np.gradient(smooth(x, 1.5))
    c, s = smooth(gx*gx-gy*gy, 4), smooth(2*gx*gy, 4)
    power = smooth(gx*gx+gy*gy, 4)
    coherent = np.hypot(c, s) > .55*power
    theta = cv2.phase(c, s)*.5
    fine = smooth((x-smooth(x, 1.1))**2, 4)
    contrast = smooth((x-smooth(x, 5.))**2, 4)
    cls = ((power > .7).astype('i')+(power > 6))*4 + 2*coherent + (fine > .08*contrast)
    iy, ix = selection
    a = theta[iy, ix]
    u, v = np.cos(a), np.sin(a)
    y = x[iy, ix]
    def sample(dx, dy):
        # OpenCV remap limits either output dimension to 32766.
        mx, my = np.float32(ix+dx), np.float32(iy+dy)
        pad = (-mx.size) % 512
        def layout(m):
            return np.pad(m, (0, pad)).reshape(-1, 512)
        return cv2.remap(x, layout(mx), layout(my), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101).ravel()[:len(y)]
    vectors = [np.ones_like(y)]
    for r in RADII:
        left, right = sample(-r*u, -r*v), sample(r*u, r*v)
        up, down = sample(r*v, -r*u), sample(-r*v, r*u)
        across = .5*(left+right)-y
        along = .5*(up+down)-y
        vectors.extend([across, along, np.abs(left-right), np.abs(up-down),
                        across*np.sign(y-smooth(x, r)[iy, ix])])
    return np.stack(vectors, 1), cls[iy, ix]


def targets(image):
    x = gray(image)
    mid, low = smooth(x, 1.6), smooth(x, 6.)
    return np.stack([x-mid, mid-low], axis=-1)


def moments(image, refs, mask):
    if mask.shape != (512, 512) or not mask.any() or len(refs) != 4:
        raise ValueError("Expected four targets and nonempty support")
    sel = np.nonzero(mask)
    d, ids = features(image, sel)
    truth = np.stack([targets(ref)[sel] for ref in refs])
    out = np.zeros((CLASSES, DIM+2, DIM+2))
    for k in np.unique(ids):
        use = ids == k
        rows = d[use].astype('d')
        y = truth[:, use].astype('d')
        cross = rows.T @ y.mean(0)
        out[k, :DIM, :DIM] = rows.T @ rows
        out[k, :DIM, DIM:] = cross
        out[k, DIM:, :DIM] = cross.T
        out[k, DIM:, DIM:] = (y.transpose(0, 2, 1) @ y).mean(0)
    return out/len(ids)


def fit(stats):
    if stats.shape != (CLASSES, DIM+2, DIM+2) or not np.isfinite(stats).all():
        raise ValueError("Invalid moment table")
    g = stats[:, :DIM, :DIM]
    cross = stats[:, :DIM, DIM:]
    ridge = .0004*np.trace(g, axis1=1, axis2=2) + 1.e-6
    coeff = np.linalg.solve(g + ridge[:, None, None]*np.eye(DIM), cross)
    power = np.sum(coeff*(g @ coeff), 1)
    truth = np.diagonal(stats[:, DIM:, DIM:], axis1=1, axis2=2)
    boost = np.sqrt(truth.clip(0)/(power.clip(0)+1.e-8)).clip(1., 3.)
    return np.stack([coeff, coeff*boost[:, None, :]]).astype('f')


def render(image, weights):
    if weights.shape != (2, CLASSES, DIM, 2) or not np.isfinite(weights).all():
        raise ValueError("Invalid regression weights")
    x = gray(image)
    d, ids = features(image, np.nonzero(np.ones_like(x)))
    bands = np.zeros((len(d), 2, 2), dtype='f')
    for k in np.unique(ids):
        use = ids == k
        bands[use] = (d[use] @ weights[:, k].transpose(1, 0, 2).reshape(DIM, 4)).reshape(-1, 2, 2)
    low = smooth(x, 6.)-x
    def compose(hi, mid):
        delta = low + (bands[:, hi, 0]+bands[:, mid, 1]).reshape(x.shape)
        return np.rint(image+delta[..., None]).clip(0, 255).astype(np.uint8)
    return [compose(0, 0), compose(1, 0), compose(1, 1)]


def screen_branch(image):
    """Offer a separate lattice-suppressed observation when peaks recur.

    Estimate excess energy across overlapping windows. Do not modify the
    original buffer. The spectral check cannot identify the physical source.
    """
    x = gray(image)
    window = np.outer(np.hanning(128), np.hanning(128)).astype('f')
    def slices(a):
        return np.lib.stride_tricks.sliding_window_view(a, (128, 128))[::64, ::64]
    logs = np.log1p(np.abs(np.fft.fft2(slices(x)*window)))
    spectrum = np.median(logs, axis=(0, 1)).astype('f')
    baseline = cv2.blur(np.pad(spectrum, 5, mode='wrap'), (11, 11))[5:-5, 5:-5]
    radius = np.fft.fftfreq(128)*128
    excess = spectrum-baseline
    excess[np.hypot(radius[:, None], radius) < 20] = 0
    peak = float(excess.max())
    if peak < 1.65:
        return image.copy(), peak
    gain = np.exp(-1.6*np.maximum(excess-.35, 0.))
    out = np.zeros_like(image)
    for channel in range(3):
        src = np.pad(image[:, :, channel].astype('f'), 64, mode='reflect')
        tiles = slices(src)*window
        filtered = np.fft.ifft2(np.fft.fft2(tiles)*gain).real
        total, weight = np.zeros_like(src), np.zeros_like(src)
        for j, k in np.ndindex(tiles.shape[:2]):
            reg = np.s_[j*64:j*64+128, k*64:k*64+128]
            total[reg] += filtered[j, k]*window
            weight[reg] += window**2
        area = np.s_[64:-64, 64:-64]
        out[:, :, channel] = np.rint(total[area]/weight[area]).clip(0, 255)
    return out, peak
