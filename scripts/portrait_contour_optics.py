"""Fit stationary defocus or motion from one 96x96 face, without a sharp reference.

Coarse spectral classification follows the local spatial-exposure study.
The refinement fits the radial signal level separately in frequency bands.
No file or case-specific measurements are used by the estimator.
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import dctn
from scipy.optimize import minimize

if __package__:
    from .portrait_contour_inverse import reconstruct, recover, replay_candidate, detail
    from .portrait_contour_correction import Correction, consensus, weak_component
else:
    from portrait_contour_inverse import reconstruct, recover, replay_candidate, detail
    from portrait_contour_correction import Correction, consensus, weak_component


def kernel(model):
    family = model["family"]
    yy, xx = np.mgrid[-15:16, -15:16].astype(np.float32)
    if family == "motion":
        theta = np.deg2rad(model["angle"])
        positions = np.linspace(-0.5, 0.5, max(9, int(model["length"] * 4))) * model["length"]
        values = np.zeros_like(xx)
        for step in positions:
            u = xx - step * np.cos(theta)
            v = yy - step * np.sin(theta)
            values += np.maximum(0, 1 - abs(u)) * np.maximum(0, 1 - abs(v))
        if model["sigma"] > 0.15:
            values = cv2.GaussianBlur(values, (0, 0), model["sigma"])
    elif family == "disk":
        values = np.zeros_like(xx)
        for i in (-0.375, -0.125, 0.125, 0.375):
            for j in (-0.375, -0.125, 0.125, 0.375):
                values += (xx + i) ** 2 + (yy + j) ** 2 <= model["radius"] ** 2
    else:
        raise ValueError(f"Unsupported kernel {family}")
    support = np.argwhere(values > max(values.max() * 1e-5, 1e-12))
    assert len(support)
    reach = int(np.max(abs(support - 15)))
    chosen = values[15 - reach : 16 + reach, 15 - reach : 16 + reach]
    return np.ascontiguousarray(chosen / chosen.sum(), dtype=np.float32)


N = 96


def frequency(n):
    f = 2 * np.pi * np.fft.fftfreq(n)
    g = 2.0 - 2.0 * np.cos(f)
    return g[:, None] + g


def response(t, n):
    p = np.zeros((n, n))
    pos = (np.arange(len(t)) - len(t) // 2) % n
    p[np.ix_(pos, pos)] = t
    return np.fft.fft2(p).real


@lru_cache
def disks():
    # 4x4 subpixel rasterizer. Include every distinct support change within the radius range.
    a = (np.arange(27) + 0.5) / 4
    values = np.unique(np.sqrt(a[:, None] ** 2 + a**2))
    limits = np.r_[1.32, values[(values > 1.32) & (values < 6.05)], 6.05]
    laws = [dict(family="disk", radius=float(r)) for r in 0.5 * (limits[1:] + limits[:-1])]
    return laws, np.stack([response(kernel(m), 190)[:96, :96] for m in laws]) ** 2


def disk_order(y):
    power = (dctn(y - y.mean(), type=1) / 190) ** 2
    power[0, :] *= 0.5
    power[:, 0] *= 0.5
    power[-1, :] *= 0.5
    power[:, -1] *= 0.5
    # REFLECT_101 and a circularly symmetric PSF share a type-I cosine basis.
    laws, h2 = disks()
    f = frequency(190)[:96, :96]
    prior = (0.003 + f) ** (-1.32)
    mask = f > 0.04
    z = power[mask]
    energy = h2[:, mask] * prior[mask]
    signal = np.maximum(1.0e-8, np.mean(z / (energy + 0.025), axis=1))
    for _ in range(3):
        model = energy * signal[:, None] + 0.00079**2
        w = energy * signal[:, None] / model
        signal *= np.sum(w * z / model, axis=1) / np.sum(w, axis=1)
    model = energy * signal[:, None] + 0.00079**2
    costs = np.mean(np.log(model) + z / model, axis=1)
    return [(float(costs[i]), laws[i]) for i in np.argsort(costs)[:4]]


def line_power(q):
    length, angle, sigma = q
    t = ((np.arange(64) + 0.5) / 64.0 - 0.5) * (length + 0.26)
    u, v = t * np.cos(np.deg2rad(angle)), t * np.sin(np.deg2rad(angle))
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    h = np.zeros((N, N))
    for i in (x, x + 1):
        for j in (y, y + 1):
            np.add.at(h, (j, i), (1.0 - abs(i - u)) * (1.0 - abs(j - v)) / 64)
    g = np.zeros(N)
    z = np.arange(-3, 4)
    g[z] = np.exp(-0.5 * (z / sigma) ** 2)
    a = np.fft.fft(g / g.sum()).real
    return (np.fft.fft2(h).real * a[:, None] * a[None, :]) ** 2


@lru_cache
def common():
    w = np.outer(np.hanning(N), np.hanning(N))
    w = w / np.linalg.norm(w)
    freq = frequency(N)
    return w, (0.004 + freq) ** (-1.31), freq > 0.06


def smear(a):
    for k in (0, 1):
        a = (4.0 * a + np.roll(a, 1, k) + np.roll(a, -1, k)) / 6.0
    return a


def line_order(y):
    window, prior, mask = common()
    z = abs(np.fft.fft2(window * (y - y.mean())))[mask] ** 2

    def cost(q):
        e = smear(line_power(q) * prior)[mask]
        signal = max(1.0e-10, float(np.mean(z / (e + 0.02))))
        for _ in range(2):
            model = e * signal + 0.0008**2
            w = e * signal / model
            signal *= np.sum(w * z / model) / w.sum()
        model = e * signal + 0.0008**2
        return float(np.mean(np.log(model) + z / model))

    grid = sorted(
        (cost([length, a, 0.415]), length, a)
        for length in (3.6, 4.9, 6.4, 8.0, 10.0, 12.6)
        for a in range(0, 180, 15)
    )
    results = []
    for _, length, a in grid[:3]:
        r = minimize(
            cost,
            [length, a, 0.415],
            method="L-BFGS-B",
            bounds=[(length - 0.65, length + 0.65), (a - 9, a + 9), (0.3, 0.53)],
            options=dict(maxiter=26, ftol=1.0e-10),
        )
        u, v, s = r.x
        results.append(
            (
                float(r.fun),
                dict(family="motion", length=float(u), angle=float(v % 180.0), sigma=float(s)),
            )
        )
    return sorted(results, key=lambda x: x[0])


def fit(raw):
    y = raw @ np.array([0.17, 0.55, 0.28]) / 255.0
    ds = disk_order(y)
    ls = line_order(y)
    # Compare the two model types in the same tapered Fourier coordinates.
    window, prior, mask = common()
    z = abs(np.fft.fft2(window * (y - y.mean())))[mask] ** 2

    def rank(law):
        e = smear(response(kernel(law), N) ** 2 * prior)[mask]
        s = max(1.0e-9, float(np.mean(z / (e + 0.02))))
        for _ in range(3):
            r = e * s + 0.0008**2
            w = e * s / r
            s *= np.sum(w * z / r) / w.sum()
        r = e * s + 0.0008**2
        return float(np.mean(np.log(r) + z / r))

    return dict(
        disk=ds,
        motion=ls,
        costs={name: rank(best[0][1]) for name, best in [("disk", ds), ("motion", ls)]},
    )


def disk_fit(raw):
    y = raw.mean(axis=2)
    z = (dctn(y - y.mean(), type=1) / 190) ** 2
    laws, h2 = disks()
    fy, fx = np.mgrid[:96, :96] / 95.0
    f = fy * fy + fx * fx
    mask = (fy > 0) & (fx > 0) & (fx < 1) & (fy < 1) & (f > 0.0025)
    z = z[mask]
    power = h2[:, mask]
    # Profile the unknown radial signal variation across broad annuli.
    prior = (f[mask] + 0.001) ** -1.3
    group = np.minimum(6, (7 * np.sqrt(f[mask])).astype(int))
    noise = 1.0 / 36.0
    cost = np.zeros(len(h2))
    for n in range(7):
        select = group == n
        values = z[select]
        model = power[:, select] * prior[select]
        s = np.mean(values / (model + 0.00025), axis=1, keepdims=True)
        for _ in range(4):
            v = model * s + noise
            weights = model * s / v
            s *= np.mean(weights * values / v, axis=1, keepdims=True) / np.maximum(
                weights.mean(axis=1, keepdims=True), 1.0e-15
            )
        v = model * s + noise
        cost += (np.log(v) + values / v).sum(1)
    return laws[cost.argmin()]


def motion_fit(raw, law):
    h, w = raw.shape[:2]
    win = np.outer(np.hanning(h), np.hanning(w))
    win /= np.linalg.norm(win)
    y = raw.mean(axis=2)
    z = np.abs(np.fft.fft2((y - y.mean()) * win)) ** 2
    fy = np.fft.fftfreq(h)[:, None] * 2
    fx = np.fft.fftfreq(w) * 2
    f = np.hypot(fx, fy)
    prior = (f**2 + 0.001) ** -1.3
    mask = f > 0.115
    groups = np.minimum((f[mask] * 6).astype(int), 6)
    obs = z[mask]

    def cost(params):
        length, angle, sigma = params
        theta = np.deg2rad(angle)
        steps = np.linspace(-0.5, 0.5, max(9, int(length * 4))) * length
        c, s = steps * np.cos(theta), steps * np.sin(theta)
        line = np.zeros((h, w))
        x, y = np.floor(c).astype(int), np.floor(s).astype(int)
        for a in (x, x + 1):
            for b in (y, y + 1):
                np.add.at(line, (b, a), (1 - abs(a - c)) * (1 - abs(b - s)) / len(steps))
        g = cv2.GaussianBlur(np.pad(np.ones((1, 1)), 3), (7, 7), sigma)
        line = np.fft.fft2(line).real
        blur = np.fft.fft2(np.roll(np.pad(g, ((0, h - 7), (0, w - 7))), (-3, -3), (0, 1))).real
        spectrum = prior * (line * blur) ** 2
        for axis in (0, 1):
            spectrum = (4 * spectrum + np.roll(spectrum, 1, axis) + np.roll(spectrum, -1, axis)) / 6
        m = spectrum[mask]
        scale = np.bincount(groups, obs / (m + 0.0004)) / np.maximum(np.bincount(groups), 1)
        for _ in range(3):
            sig = m * scale[groups]
            v = sig + 1.0 / 36.0
            weights = sig / v
            scale *= np.bincount(groups, weights * obs / v) / np.maximum(
                np.bincount(groups, weights), 1.0e-9
            )
        v = m * scale[groups] + 1.0 / 36.0
        return (np.log(v) + obs / v).mean()

    length, angle = law["length"], law["angle"]
    pick = minimize(
        cost,
        [length, angle, 0.422],
        bounds=[(length - 0.25, length + 0.35), (angle - 4.0, angle + 4.0), (0.30, 0.54)],
        method="L-BFGS-B",
        options={"ftol": 1.0e-9, "maxiter": 18},
    )
    length, a, s = pick.x
    return dict(family="motion", length=float(length), angle=float(a % 180.0), sigma=float(s))


def estimate(raw):
    """First compare both families in the same Fourier window, then refine."""
    if raw.dtype != np.uint8 or raw.shape != (N, N, 3):
        raise ValueError("Expected a 96x96 RGB8 observation")
    result = fit(raw)
    if result["costs"]["disk"] <= result["costs"]["motion"]:
        return disk_fit(raw)
    fitted = motion_fit(raw, result["motion"][0][1])
    # Transverse width is weakly identified. Use a fixed subpixel footprint.
    return dict(fitted, sigma=0.48)


def predict(raw, correction=None):
    """Return one replay-checked candidate or abstain."""
    if raw.dtype != np.uint8 or raw.shape != (N, N, 3):
        raise ValueError("Expected a 96x96 RGB8 observation")
    if not np.any(raw != raw[0, 0]):
        return None
    k = kernel(estimate(raw))
    if correction is None:
        return reconstruct(raw, k)
    anchor = recover(raw, k)
    baseline = max(detail(raw), 1.e-4)
    original = replay_candidate(raw, k, anchor, baseline)
    if original is None:
        # The network was not trained on the mild Gaussian fallback.
        return reconstruct(raw, None)
    first, second = correction(raw, anchor, k)
    shared = consensus(anchor, first, second)
    adjustment = weak_component(.75*second + .25*shared, k)
    return replay_candidate(raw, k, anchor + adjustment, baseline) or original


def main():
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--correction", type=Path, help="Optional experimental local ONNX model")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for the correction")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new PNG output path")
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    image = cv2.imdecode(np.frombuffer(args.observation.read_bytes(), np.uint8), 1)
    if image is None or image.shape != (96, 96, 3):
        parser.error("Input must be a 96x96 cropped portrait")
    correction = Correction(args.correction, cpu=args.cpu) if args.correction else None
    result = predict(image, correction)
    if correction is not None:
        print("Correction backend", correction.device or "not used")
    if result is None:
        parser.exit(1, "No hypothesis passed the replay and detail checks.\n")
    ok, data = cv2.imencode(".png", result.pixels)
    if not ok:
        raise IOError("PNG encoding failed")
    with args.output.open("xb") as stream:
        stream.write(data.tobytes())
    print(f"RMS={result.rms:.6f} peak={result.peak:.6f} detail_gain={result.detail_gain:.3f}")


if __name__ == "__main__":
    main()
