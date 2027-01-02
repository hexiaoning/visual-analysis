"""Test coupled eye and independent lip detail hypotheses against one exposure."""
import cv2
import numpy as np

PARTS = ((192, 236, 48), (320, 236, 48), (256, 374, 68))


def build(examples):
    """Keep paired eyes together under reflection. Training input is sharp gray8."""
    result = []
    for images, valid in examples:
        if images.shape != (4, 512, 512) or images.dtype != np.uint8 or valid.shape != (512, 512):
            raise ValueError("expected a supported training crop")
        if not np.isfinite(valid).all() or valid[180:430, 100:412].min() < .999:
            continue
        for im in np.concatenate((images, images[:, :, ::-1])):
            patches = np.stack([im[y-56:y+56, x-92:x+92] for x, y, _ in PARTS])
            result.append(patches)
    if len(result) < 32:
        raise ValueError("insufficient supported training crops")
    return np.stack(result)


def blur(z, sigma):
    return cv2.GaussianBlur(z, (0, 0), sigma)


def band(z):
    return z-blur(z, 10.)


def match(patch, observed, half):
    """Search displacement on a half-resolution grid at several blur scales."""
    if observed.std() < 1.:
        return (0., 0, 0, 0.)
    small = cv2.resize(patch.astype('f'), (92, 56), interpolation=cv2.INTER_AREA)
    x = 46-half//2
    small = small[:, x-12:92-x+12]
    residual = small-blur(small, 5.)
    best = None
    for sx, sy in ((1., 1.), (3., 3.), (5., 1.5), (1.5, 5.)):
        view = cv2.GaussianBlur(residual, (0, 0), sx, sigmaY=sy)
        score = cv2.matchTemplate(view, observed, cv2.TM_CCOEFF_NORMED)
        _, value, _, (u, v) = cv2.minMaxLoc(score)
        window = view[v:v+32, u:u+half]
        gain = float(np.clip(observed.std()/max(.5, window.std()), .6, 1.55))
        if best is None or value > best[0]:
            best = (value, 2*(u-12), 2*(v-12), gain)
    return best


def choices(rows, indices):
    """Prefer similar observations, avoiding consecutive frames of the same exposure."""
    scores = rows[:, indices, 0].mean(1)
    selected = []
    for j in np.argsort(-scores, kind='stable'):
        if all(j//8 != k//8 for k in selected):
            selected.append(int(j))
            if len(selected) == 4:
                return selected
    raise ValueError("need four distinct training exposures")

def generate(raw, center, valid, bank):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or
            center.shape != raw.shape or center.dtype != np.uint8 or
            valid.shape != raw.shape[:2] or not np.isfinite(valid).all() or
            bank.shape[1:] != (3, 112, 184) or bank.dtype != np.uint8 or
            len(bank) < 32 or len(bank) % 8):
        raise ValueError("invalid image, mask or component atlas")
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    observed = cv2.resize(band(gray), (256, 256), interpolation=cv2.INTER_AREA)
    targets = [observed[(y-32)//2:(y+32)//2, (x-w)//2:(x+w)//2]
               for x, y, w in PARTS]
    rows = np.asarray([[match(p, t, w) for p, t, (_, _, w) in zip(entry, targets, PARTS)]
                       for entry in bank])
    eyes = choices(rows, [0, 1])
    lips = choices(rows, [2])
    base = band(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f'))
    support = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    deltas, records = [], []
    for a, b in zip(eyes, lips):
        delta = np.zeros_like(base)
        info = []
        for k, ((x, y, w), j) in enumerate(zip(PARTS, (a, a, b))):
            value, u, v, gain = rows[j, k]
            info.append([j, value, u, v, gain])
            ox, oy = 92+int(u), 56+int(v)
            patch = band(bank[j, k].astype('f'))[oy-32:oy+32, ox-w:ox+w]
            area = np.s_[y-32:y+32, x-w:x+w]
            yy, xx = np.mgrid[-32:32, -w:w]
            mask = np.clip(2.2*(1.-(xx/w)**2-(yy/32)**2), 0., 1.)
            amount = np.clip((value-.3)/.42, 0., 1.)
            delta[area] = mask*amount*(gain*patch-base[area])
        delta *= np.minimum(1., support/12.)
        records.append(info)
        deltas.append(delta)
    frames = [center]
    for weight in (.9, .42):
        for delta in deltas:
            frames.append(np.rint(center+weight*delta[..., None]).clip(0, 255).astype('uint8'))
    return np.stack(frames), records


def lower_guard(raw):
    """Abstain when both lower-face strips depart from the upper-face chroma."""
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("expected BGR8")
    b, g, r = cv2.split(raw.astype('f'))
    chroma = np.stack([r-g, b-g], -1)
    def strip(y):
        return np.median(chroma[y-22:y+22, 200:312], axis=(0, 1))
    upper = strip(210)
    nose, lips = strip(312)-upper, strip(374)-upper
    return bool(min(np.linalg.norm(nose), np.linalg.norm(lips)) > 24.
                and nose@lips > .8*np.linalg.norm(nose)*np.linalg.norm(lips))


def protect(raw, center, frames):
    """Never change the upper face when suppressing lip detail."""
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or
            frames.shape != (9, 512, 512, 3) or frames.dtype != np.uint8):
        raise ValueError("invalid candidate bank")
    if not lower_guard(raw):
        return frames
    safe = frames.copy()
    safe[1:, 342:406, 188:324] = center[342:406, 188:324]
    return safe