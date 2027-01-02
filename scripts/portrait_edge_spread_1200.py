"""Estimate local edge spread from a single aligned observation."""
import cv2
import numpy as np


def smooth(x, scale):
    return cv2.GaussianBlur(x, (0, 0), scale)


def gradient(x):
    return np.stack([cv2.Sobel(x, -1, k, 1-k, scale=.125) for k in (1, 0)], -1)


def width(small, broad):
    """Estimate the sigma of a Gaussian step from peak derivatives at 1 and 3 px."""
    ratio = np.square(small) / np.maximum(np.square(broad), 1.e-6)
    return np.sqrt(np.clip((9 - ratio) / np.maximum(ratio - 1, .01), 0, 36))


def displacement(y):
    fine = gradient(smooth(y, 1))
    broad = gradient(smooth(y, 3))
    mag = np.linalg.norm(fine, axis=2)
    normal = fine / np.maximum(mag[..., None], .01)
    across = np.sum(normal * broad, axis=2)
    # Infer width at gradient ridges, then extend across the blurred transition.
    ridge = np.maximum(0, mag - smooth(mag, 1.5))
    weight = ridge * (across > .5) * (mag > 1.04 * across)
    spread = smooth(weight * width(mag, across), 4) / (smooth(weight, 4) + .015)
    slope = np.sum(normal * gradient(mag), axis=2)
    offset = -slope * (1 + spread**2) / (mag + .5)
    offset *= np.exp(-.5 * (offset / (spread + .5))**2)
    return normal * (np.clip(offset, -3, 3) * np.clip((spread - .8) / 2, 0, 1))[..., None]


def proposals(raw, donor):
    """Contract edge profiles, adding decoder detail where normals agree."""
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (raw, donor)):
        raise ValueError('expected 512 square BGR bytes')
    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
    def byte(x):
        return np.clip(np.rint(x), 0, 255).astype(np.uint8)

    y = gray(raw)
    grid = np.indices(y.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
    shift = displacement(y)
    edge = cv2.remap(y, grid + shift, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)
    change = edge - y
    bound = np.sqrt(smooth((y - smooth(y, 3))**2, 3) + 1)
    change += np.clip(.55 * (y - smooth(y, 1.6)), -bound, bound)
    # Local cross-correlation of gradient vectors, with no fit to a reference.
    prior = gray(donor)
    a, b = [gradient(smooth(x, 2)) for x in (y, prior)]
    def dot(x, z):
        return smooth(np.sum(x*z, axis=2), 6)
    agreement = dot(a, b) / np.sqrt((dot(a, a)+.25)*(dot(b, b)+.25))
    texture = np.clip((agreement-.2)*1.4, 0, 1) * (prior - smooth(prior, 3))
    x = raw.astype(np.float32)
    return np.stack([byte(x + c[..., None]) for c in
                     (.55*change, change, .65*change+.65*texture, .35*change+texture)] + [donor])


def decide(report, support, score, *, prefer_edge=False):
    """Prefer a supported edge reconstruction to a synthesized replacement."""
    from portrait_display_probes_1115 import select
    if len(support) != 4 or not np.isfinite([*support, score]).all():
        return []
    if min(support) < .5 or score < .4:
        return []
    rows = report['rows']
    ids = [j for j, r in enumerate(rows) if select([r], [])]
    links = {tuple(sorted(pair)) for pair in report['links']}
    out = []
    for j in sorted(ids, key=lambda k: (int(prefer_edge and k < 2), rows[k]['feature'] + rows[k]['match'] +
                    .12 * np.tanh(rows[k]['clarity']/2)), reverse=True):
        if all(tuple(sorted((i, j))) in links for i in out):
            out.append(j)
    return out

def suppress_peaks(pic):
    """Overlap-add narrow spectral corrections; leave DC and low frequencies alone."""
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = np.outer(np.hanning(64), np.hanning(64))
    f = np.fft.fftfreq(64)
    high = np.hypot(f[:, None], f) > .18
    delta = np.zeros_like(y)
    weights = np.zeros_like(y)
    for v in range(0, 449, 16):
        for u in range(0, 449, 16):
            sl = np.s_[v:v+64, u:u+64]
            block = y[sl]
            spec = np.fft.fft2((block-block.mean()) * win)
            power = np.abs(spec)**2
            energy = power[high].sum() + 1.e6
            if power[high].max() > .022 * energy:
                limit = np.sqrt(.009 * energy)
                change = np.minimum(0., limit / np.maximum(np.abs(spec), 1.) - 1.)
                delta[sl] += np.fft.ifft2(spec * change * high).real * win
            weights[sl] += win**2
    correction = 2.5 * delta / np.maximum(weights, .5)
    return np.clip(np.rint(pic + np.clip(correction[..., None], -4, 4)), 0, 255).astype(np.uint8)


def conservative(raw, bank, support, score, assess, calibration):
    """Protect already legible edges; prefer full decoder detail on weak captures."""
    from portrait_display_probes_1115 import clarity, periodicity
    protect = clarity(raw, calibration) >= 0 and periodicity(raw) <= .08
    full = bank.copy()
    if protect:
        for j in range(2):
            if j == 0 and clarity(raw, calibration) > 1.5:
                full[j] = cv2.addWeighted(raw, .45, bank[j], .55, 0.)
            for _ in range(2):
                if periodicity(full[j]) <= .05:
                    break
                full[j] = suppress_peaks(full[j])
    info = assess(raw, full)
    ids = decide(info, support, score, prefer_edge=protect)
    if not protect and ids and 4 not in ids:
        from portrait_display_probes_1115 import select
        if select([info['rows'][4]], []):
            links = {tuple(sorted(pair)) for pair in info['links']}
            ids = [4] + [i for i in ids if (i, 4) in links]
    return full, info, ids