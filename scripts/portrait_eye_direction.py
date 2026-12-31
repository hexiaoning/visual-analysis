"""Eye-region motion proposals for aligned 512px portraits, not gaze estimates."""
import cv2
import numpy as np


def centers(prior):
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError("Expected a 512px BGR8 portrait")
    gray = cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = cv2.GaussianBlur(gray, (0, 0), 12.) - cv2.GaussianBlur(gray, (0, 0), 4.)
    y, x = np.mgrid[-14:15, -19:20]
    window = np.exp(-.5*((x/15.)**2+(y/9.)**2))
    result = []
    for u in (195, 317):
        score = dark[225:254, u-19:u+20]*window
        iy, ix = np.unravel_index(score.argmax(), score.shape)
        result.append((u+int(x[iy, ix]), 239+int(y[iy, ix]), float(score[iy, ix])))
    return result


def shifted(prior, displacement):
    """Move both dark cores in the same direction with a tapered boundary."""
    if not np.isfinite(displacement) or abs(displacement) > 9:
        raise ValueError("Displacement must be finite and at most 9 pixels")
    anchors = centers(prior)
    if min(p[2] for p in anchors) < 4.:
        return prior.copy()
    result = prior.copy()
    for cx, cy, _ in anchors:
        y, x = np.mgrid[-23:24, -40:41].astype(np.float32)
        # Keep the center rigid so the iris does not shear as it moves.
        u = np.maximum(np.abs(x)-17, 0)/23
        v = np.maximum(np.abs(y)-8, 0)/15
        taper = np.cos(u*np.pi/2)**2*np.cos(v*np.pi/2)**2
        result[cy-23:cy+24, cx-40:cx+41] = cv2.remap(
            prior, cx+x-displacement*taper, cy+y, cv2.INTER_CUBIC)
    return result


def coherent(first, second):
    """Check local motion in both eyes, including direction and amplitude."""
    a, b = centers(first), centers(second)
    if min(point[2] for point in a+b) < 4.:
        return False
    left, right = [v[0]-u[0] for u, v in zip(a, b)]
    return left*right > 0 and min(abs(left), abs(right)) >= 4 and abs(left-right) <= 6