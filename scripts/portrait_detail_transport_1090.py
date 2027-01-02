"""Separate structural movement from local contrast in four intensity predictions."""
import cv2
import numpy as np


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def motion(mean, change):
    """Regularized local least squares in luminance units per pixel."""
    y = smooth(mean, 3.)
    gx, gy = [cv2.Sobel(y, -1, k, 1-k, scale=.125) for k in (1, 0)]
    delta = smooth(change, 3.)
    def avg(z):
        return cv2.boxFilter(z, -1, (23, 23))
    a, b, c = avg(gx*gx)+.25, avg(gx*gy), avg(gy*gy)+.25
    u, v = avg(gx*delta), avg(gy*delta)
    det = a*c-b*b
    dx, dy = (c*u-b*v)/det, (a*v-b*u)/det
    return dx, dy, delta-gx*dx-gy*dy


def transport(bank, valid):
    """Carry detail along estimated motion, limit innovations to supported pixels."""
    if bank.shape != (9, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("expected the original nine BGR8 candidates")
    if valid.shape != (512, 512) or not np.isfinite(valid).all():
        raise ValueError("invalid crop support")
    planes = np.stack([cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in bank[1:5]]).astype('f')
    mean = planes.mean(0)
    y, x = np.indices(mean.shape, dtype='f')
    support = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    support = np.clip((support-10.)/10., 0., 1.)
    region = np.clip(1.5-((x-256)/154)**2-((y-295)/134)**2, 0., 1.)
    weight = support*region
    out = []
    for plane, source in zip(planes, bank[5:]):
        dx, dy, remainder = motion(mean, plane-mean)
        scale = 3.5*weight/np.maximum(1., np.hypot(dx, dy)/2.)
        moved = cv2.remap(source, x+dx*scale, y+dy*scale, cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)
        # A residual not explained by local translation can reveal an opening lid.
        innovation = np.clip(2.5*remainder, -22., 22.)*weight
        pic = np.rint(moved+innovation[..., None]).clip(0, 255).astype('uint8')
        out.append(pic)
    return np.stack(out)


def supported_pair(raw, pictures, screening):
    """A second state must improve joint replay over the strongest single fit."""
    from portrait_echo_1008 import fit
    from portrait_transfer_test_1079 import subset
    rows = screening["rows"]
    if len(rows) != 13 or len(pictures) != len(rows):
        raise ValueError("expected center and three groups of four")
    fallback = subset(screening, range(5, 9)) or subset(screening, range(9))
    eligible = {j for j, r in enumerate(rows) if r["clear"] and
                min(r["train"], r["eye"]) >= .55 and r["detector"] >= .32}
    if not eligible:
        return [], []
    top = max(rows[j]["eye"]+rows[j]["train"] for j in eligible)
    pairs = []
    for i, j in screening["links"]:
        if i not in eligible or j not in eligible:
            continue
        midpoint = cv2.addWeighted(pictures[i], .5, pictures[j], .5, 0.)
        z = fit(raw, midpoint)
        gain = z["eye"]+z["train"]-top
        pairs.append((gain, i, j))
    if pairs and max(pairs)[0] > 0:
        _, i, j = max(pairs)
        return [i, j], pairs
    return fallback[:1], pairs