"""Reference-only local registration controls for portrait detail checks."""
import cv2
import numpy as np

from portrait_detail_gate import detail_gate

BOXES = ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160))


def compare(source, target, mask, radius=6):
    """Choose translations on the middle band alone. Test both texture bands.

    Use a common interior so that moving a feature cannot add unmeasured
    pixels. Return disjoint feature counts, excluding overlapping rectangles.
    """
    if (np.shape(source) != (3, 512, 512) or np.shape(target) != (3, 512, 512)
            or mask.shape != (512, 512) or not isinstance(radius, int)
            or not 0 <= radius <= 16 or not np.isfinite(mask).all()):
        raise ValueError("Expected two band pyramids and a valid support mask")
    size = 2*radius+1
    valid = cv2.erode((mask == 1).astype('uint8'), np.ones((size, size), 'uint8'))
    stats = np.zeros((3, 3), dtype=float)
    shifts = []
    yy, xx = np.indices((size, size))
    cost = .001*((xx-radius)**2+(yy-radius)**2)
    for x, y, w in BOXES:
        roi = np.s_[y:y+88, x:x+w]
        keep = valid[roi].copy()
        valid[roi] = 0
        if keep.sum() < 512:
            return None
        area = source[1][y-radius:y+88+radius, x-radius:x+w+radius]
        key = target[1][roi]
        dot = cv2.matchTemplate(area, key*keep, cv2.TM_CCORR)
        ss = cv2.matchTemplate(area*area, keep.astype('f'), cv2.TM_CCORR)
        sim = 2*dot/(np.maximum(ss, 0.)+(key*key*keep).sum()+1e-5)
        _, _, _, (u, v) = cv2.minMaxLoc(sim-cost)
        dx, dy = u-radius, v-radius
        shifts.append((dx, dy))
        a = source[:, y+dy:y+88+dy, x+dx:x+w+dx]
        b = target[:, y:y+88, x:x+w]
        for row, arr in zip(stats, (a*a, b*b, a*b)):
            row += (arr*keep).sum((1, 2), dtype=float)
    aa, bb, ab = stats
    scores = 2*ab/(aa+bb+1e-6)
    energy = np.sqrt(aa/(bb+1e-6))
    return dict(shifts=shifts, scores=scores.tolist(), energy=energy.tolist(),
                passed=bool(detail_gate(scores[:, None], energy[:, None])[0]))