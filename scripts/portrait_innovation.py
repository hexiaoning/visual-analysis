"""Separate observed contrast from unsupported detail in generated portraits."""
import cv2
import numpy as np


def layers(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Need aligned 512x512 BGR8")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    stack = [y]+[cv2.GaussianBlur(y, (0, 0), s) for s in (1., 2.5, 6., 14.)]
    return [a-b for a, b in zip(stack, stack[1:])], stack[-1]


def innovation(x, y, window):
    """Separate the local prediction along x from its unexplained residual."""
    def mean(a):
        return cv2.boxFilter(a, -1, (window, window))

    xx, xy = mean(x*x), mean(x*y)
    coefficient = xy / np.maximum(xx, 1.e-5)
    residual = y-coefficient*x
    strength = np.sqrt((xx+.04)/(mean(residual*residual)+.04))
    return residual*np.minimum(1., strength), np.clip(coefficient-1., 0., .5)*x


def proposals(observation, generated):
    """Vary new detail independently from the gain on recorded edges."""
    a, coarse = layers(observation)
    b, shading = layers(generated)
    base = observation.astype('f')
    new = np.zeros_like(coarse)
    gain = np.zeros_like(coarse)
    for i, (x, y) in enumerate(zip(a, b)):
        delta, boost = innovation(x, y, (15, 25, 45, 69)[i])
        new += delta
        gain += (.65*boost+(.14, .15, .06, 0.)[i]*x)
    new += np.clip(shading-coarse, -12., 12.)
    for amount in (.18, .4, .65, .9, 1.25):
        yield np.clip(np.rint(base+(gain+amount*new)[..., None]), 0, 255).astype(np.uint8)


def choose(fit, sharp, distinct):
    """Choose the best measured agreement after a relative clarity check."""
    f, s = np.asarray(fit), np.asarray(sharp)
    if (f.shape != (15,) or s.shape != f.shape or not np.isfinite([f, s]).all()
            or (s < 0.).any()):
        raise ValueError("Expected fourteen proposals and an observation")
    # 0..1 are raw model views, 2..3 are direct edge injection controls.
    # Never select multiple strengths of one generated view.
    order = sorted(range(4, 14), key=lambda k: (-f[k], -s[k]))
    kept = []
    for k in order:
        if f[k] < .75 or s[k] < max(1.12*s[-1], .88*s[k%2]) or s[k] <= 0.:
            continue
        if all(k%2 != j%2 and distinct(k, j) for j in kept):
            kept.append(k)
    return kept


def matched_texture(observation, generated, amount):
    """Retain model shading and local contrast, steering edges toward observations."""
    if not np.isfinite(amount) or not 0. <= amount <= 1.:
        raise ValueError("Mix must lie in the unit interval")
    a, _ = layers(observation)
    b, _ = layers(generated)
    change = np.zeros_like(a[0])
    for i, (x, y) in enumerate(zip(a, b)):
        width = (19, 33, 51, 79)[i]

        def rms(z):
            return np.sqrt(cv2.boxFilter(z*z, -1, (width, width))+.04)

        observed, synthetic = rms(x), rms(y)
        target = np.clip(synthetic, observed*.95, observed*(1.45 if i < 2 else 1.25))
        # Bound the amplification of weak responses in either image.
        w = amount*(1., .91, .74, .46)[i]
        mix = x*np.minimum(2., synthetic/observed)*w+y*(1.-w)
        change += mix*np.clip(target/rms(mix), .45, 2.)-y
    return np.rint(generated.astype('f')+change[..., None]).clip(0, 255).astype(np.uint8)


def choose_texture(fit, sharp, different):
    """Pick the most supported generated view still retaining broad-scale contrast."""
    f, s = np.asarray(fit), np.asarray(sharp)
    if (f.shape != (7,) or s.shape != f.shape or not np.isfinite([f, s]).all()
            or (s < 0.).any()):
        raise ValueError("Expected three pairs and an observation")
    ids = []
    for j in sorted(range(6), key=lambda k: -f[k]*min(s[k], 1.25*s[-1])):
        if f[j] < .75 or s[j] <= 0 or s[j] < 1.05*s[-1]:
            continue
        if all(j%2 != k%2 and different(j, k) for k in ids):
            ids.append(j)
    return ids


def replay_costs(images):
    """Best Gaussian reblur error per proposal on the central face crop."""
    if images.shape != (21, 512, 512, 3) or images.dtype != np.uint8:
        raise ValueError("Expected 20 candidates followed by their observation")
    def crop(x):
        return cv2.cvtColor(x[148:450, 96:416], cv2.COLOR_BGR2GRAY).astype('f')

    obs = crop(images[-1])
    region = np.s_[32:-32, 32:-32]
    spec = [(0, 0.), (9, 1.), (17, 2.), (33, 4.), (65, 8.)]
    measured = []
    for image in images[:-1]:
        y = crop(image)
        errors = []
        for kernel, sigma in spec:
            q = cv2.GaussianBlur(y, (kernel, kernel), sigma) if kernel else y
            errors.append(float(np.sqrt(((q[region]-obs[region])**2).mean())))
        measured.append(errors)
    return np.asarray(measured)


def choose_replay(fit, sharp, costs, different, *, require_blur=False):
    """Require a replay within the measured contrast envelope before ranking."""
    f, s, c = map(np.asarray, (fit, sharp, costs))
    if (f.shape != (21,) or s.shape != f.shape or c.shape != (20, 5)
            or not np.isfinite([f, s]).all() or not np.isfinite(c).all()
            or (s < 0).any() or (c < 0).any()):
        raise ValueError("Expected fit, clarity and five replay errors per view")
    allowed = [j for j in range(20) if f[j] >= .75 and s[j] > 0.
               and s[j] >= 1.12*s[-1] and min(c[j]) <= 2.+3.*s[-1]]
    if require_blur:
        allowed = [j for j in allowed if c[j, 0] > 0. and min(c[j]) <= .95*c[j, 0]]
    # Avoid rewarding arbitrary high-frequency amplification.
    def utility(j):
        gain = 1.-min(c[j])/c[j, 0] if require_blur else 0.
        return (1.+gain)*f[j]*min(s[j], 1.35*s[-1])/(1.+min(c[j])/(4.+12.*s[-1]))
    kept = []
    for j in sorted(allowed, key=utility, reverse=True):
        if all(j%2 != k%2 and different(k, j) for k in kept):
            kept.append(j)
    return kept
