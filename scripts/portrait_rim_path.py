"""Exploratory paired-rim hypotheses on aligned single-exposure portraits."""
import cv2
import numpy as np


def contours(parameters, samples=64):
    """Two tilted superellipses with a shared bridge and perspective taper."""
    p = np.asarray(parameters, np.float32)
    if p.ndim != 2 or p.shape[1] != 8 or not np.isfinite(p).all() or samples < 8:
        raise ValueError("Expected finite eight-parameter shapes")
    cx, cy, width, height, gap, slope, taper, power = p.T[:, :, None, None]
    if (np.minimum(width, height) <= 0).any() or (abs(taper) >= 1).any() or (power <= 0).any():
        raise ValueError("Invalid lens shape")
    a = np.arange(samples, dtype=np.float32)*np.float32(2*np.pi/samples)
    side = np.array([-1., 1.], np.float32)[None, :, None]
    rx = width*(1+side*taper)
    ry = height*(1+.3*side*taper)
    def signed(q):
        return np.sign(q)*np.abs(q)**power
    dx = side*(rx+gap*.5)+rx*signed(np.cos(a))
    dy = ry*signed(np.sin(a))
    return np.stack([cx+dx-dy*slope, cy+dy+dx*slope], -1)


def _score(image, p, start):
    path = contours(p, 48)
    # Alternate arcs are held out of the shape search.
    path = path.reshape(len(p), 2, 12, 4, 2)[:, :, start::2].reshape(len(p), 2, 24, 2)
    center = contours(p, 48).mean(2, keepdims=True)
    normal = path-center
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1.e-6)
    def at(offset):
        grid = (path+normal*offset).reshape(len(p), -1, 2)
        return cv2.remap(image, grid, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).reshape(len(p), 2, 24)
    inside, outside, line = at(-11.), at(11.), at(0.)
    contrast = .5*(inside+outside)-line-.18*np.abs(inside-outside)
    scores = np.tanh(contrast/9.).reshape(len(p), 2, 6, 4).mean(3)
    return .5*scores.mean((1, 2))+.5*scores.mean(2).min(1)


def search(raw):
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8")
    im = cv2.GaussianBlur(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f'), (0, 0), 2.2)
    rng = np.random.default_rng(851)
    lo = np.array([201, 198, 39, 26, 6, -.32, -.38, .56])
    hi = np.array([311, 273, 76, 54, 33, .32, .38, 1.])
    p = rng.uniform(lo, hi, (8192, 8))
    for ratio in (.14, .065, .026, .012):
        elite = p[np.argsort(-_score(im, p, 0))[:96]]
        p = np.concatenate([elite, np.clip(np.repeat(elite, 24, 0)
                            +rng.normal(size=(2304, 8))*(hi-lo)*ratio, lo, hi)])
    train = _score(im, p, 0)
    check = _score(im, p, 1)
    j = int(np.argmax(train))
    return p[j], float(train[j]), float(check[j])


def rim_map(parameters):
    curves = contours(np.asarray(parameters)[None], 128)[0]
    mask = np.zeros((512, 512), np.uint8)
    lines = np.rint(curves*16).astype(np.int32)
    cv2.polylines(mask, list(lines), True, 255, 5, cv2.LINE_AA, shift=4)
    bridge = np.stack([curves[0, 122], curves[1, 70]])
    middle = bridge.mean(0)-[0., 5.]
    points = np.rint(np.stack([bridge[0], middle, bridge[1]])*16).astype(np.int32)
    cv2.polylines(mask, [points], False, 255, 5, cv2.LINE_AA, shift=4)
    return cv2.GaussianBlur(mask.astype('f')/255., (0, 0), 1.1)


def render(raw, states, parameters, contrast):
    """Apply an optional rim along the predicted motion, preserving chroma."""
    if (len(states) != 4 or not 0 <= contrast <= 80 or
            any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (raw, *states))):
        raise ValueError("Expected four aligned BGR8 states and bounded contrast")
    src = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    rim = rim_map(parameters)
    y, x = np.indices(src.shape, dtype=np.float32)
    warped = []
    for p in states:
        flow = cv2.calcOpticalFlowFarneback(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY),
                                            src, None, .5, 3, 39, 4, 7, 1.5, 0)
        u, v = cv2.split(cv2.GaussianBlur(flow, (0, 0), 6.).clip(-20., 20.))
        warped.append(cv2.remap(rim, x+u, y+v, cv2.INTER_LINEAR))
    average = np.average(warped, axis=0, weights=[1, 2, 2, 1])
    output = []
    for p, m in zip(states, warped):
        delta = np.rint(contrast*(.65*cv2.GaussianBlur(average, (0, 0), 5.)-m))
        delta = np.clip(delta, -p.min(2).astype('f'), 255.-p.max(2))
        output.append((p+delta[..., None]).astype(np.uint8))
    return output


def blurred_search(raw):
    """Search on both lenses and integrate dark-edge evidence along a line."""
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8")
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    dark = cv2.GaussianBlur(gray, (0, 0), 10.)-cv2.GaussianBlur(gray, (0, 0), 2.)
    signal = dark/np.sqrt(16.+cv2.GaussianBlur(dark*dark, (0, 0), 14.))
    # Estimate absence of dark rim evidence relative to parallel flanks.
    center = np.array([256., 236., 58., 38., 16., 0., 0., .76])
    dev = np.array([18., 17., 10., 9., 7., .14, .18, .13])

    def score(p):
        paths = contours(p[:, :8], 32)
        radius = paths-paths.mean(2, keepdims=True)
        n = radius/np.linalg.norm(radius, axis=-1, keepdims=True)
        motion = p[:, None, None, 8:10].astype('f')
        def response(grid):
            return cv2.remap(signal, grid.reshape(len(p), -1, 2), None,
                             cv2.INTER_LINEAR).reshape(len(p), 2, -1)
        value = 0.
        for t in (-.5, -.25, 0., .25, .5):
            x = paths + t*motion
            value += response(x)-.5*(response(x-10*n)+response(x+10*n))
        arcs = (value/5.).reshape(len(p), 2, 8, 4).mean(3)
        lens = np.tanh(arcs).mean(2)
        support = lens.mean(1)*.6+lens.min(1)*.4
        penalty = .018*np.sum(((p[:, :8]-center)/dev)**2, axis=1)
        return support-penalty

    rng = np.random.default_rng(915)
    p = np.column_stack([center+rng.normal(size=(2048, 8))*dev*.65,
                         rng.normal(size=(2048, 2))*14.])
    for size in (.45, .25, .12, .06):
        p[:, :8] = np.clip(p[:, :8], center-2*dev, center+2*dev)
        p[:, 8:] = np.clip(p[:, 8:], -48., 48.)
        best = p[np.argsort(-score(p))[:48]]
        p = np.concatenate([best, np.repeat(best, 20, 0)
                            +rng.normal(size=(960, 10))*np.r_[dev, 18., 18.]*size])
    return best[0]


def exposure_fit(raw, params):
    """Least-squares attenuation of a blurred frame in a band of the input."""
    params = np.asarray(params, dtype=np.float32)
    if params.shape != (10,) or not np.isfinite(params).all():
        raise ValueError("Expected eight shape parameters and a two-vector")
    mask = rim_map(params[:8])
    kernel = np.zeros((65, 65), np.float32)
    if np.max(np.abs(params[8:])) > 60:
        raise ValueError("Path too long")
    for t in np.linspace(-.5, .5, 65):
        x, y = 32+t*params[8:]
        i, j = int(x), int(y)
        kernel[j:j+2, i:i+2] += np.outer([1-y+j, y-j], [1-x+i, x-i])
    projected = cv2.filter2D(mask, -1, kernel/kernel.sum())
    def band(p):
        return cv2.GaussianBlur(p, (0, 0), 1.5)-cv2.GaussianBlur(p, (0, 0), 9.)
    v = band(projected)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    if not np.ptp(gray):
        return 0., 0.
    y = -band(gray.astype('f'))
    strength = float(np.clip(np.sum(v*y)/max(1.e-5, np.sum(v*v)), 0., 64.))
    return strength, float(np.mean((y*y-(y-strength*v)**2)[146:324, 92:420]))
