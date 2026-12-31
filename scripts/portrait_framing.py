"""Single-frame portrait proposals with reversible face framing."""
import cv2
import numpy as np
from portrait_supported_crop import supported_crop


def views():
    center = np.array([255.5, 260.])
    for sx, sy in [(1., 1.), (.82, .82), (1.16, 1.16), (1., .76), (1., 1.22)]:
        scale = np.diag([sx, sy])
        yield np.column_stack([scale, center-scale@center])


def support(mask):
    if mask.shape != (512, 512) or not np.isfinite(mask).all():
        raise ValueError("Expected finite 512px coverage")
    return min(float(np.mean(mask[y:y+88, x:x+w] == 1))
               for x, y, w in [(128, 192, 128), (256, 192, 128),
                               (196, 268, 120), (176, 330, 160)])


def proposals(source, affine, generate):
    """Resample directly from the input and never replace unseen pixels."""
    raw, mask = supported_crop(source, affine)
    if support(mask) < .75:
        return []
    outputs = []
    for view in views():
        transform = view @ np.vstack([affine, [0., 0., 1.]])
        picture, _ = supported_crop(source, transform)
        result = generate(picture)
        if result.shape != raw.shape or result.dtype != np.uint8:
            raise ValueError("Invalid generator output")
        inverse = cv2.invertAffineTransform(view)
        restored = cv2.warpAffine(result, inverse, (512, 512), flags=cv2.INTER_CUBIC)
        coverage = cv2.warpAffine(np.ones_like(mask), inverse, (512, 512))
        good = np.uint8((coverage == 1) & (mask == 1))
        distance = cv2.distanceTransform(good, cv2.DIST_L2, 5)
        alpha = np.clip((distance-2.)/18., 0., 1.)[..., None]
        outputs.append(np.rint(raw*(1.-alpha)+restored*alpha).astype('uint8'))
    return outputs


def assimilate(raw, bank, motion):
    """Correct uncertain details using local covariance with simulated exposures."""
    v = np.asarray(motion, 'f')
    if (v.shape != (2,) or not np.isfinite(v).all() or np.linalg.norm(v) > 64.01
            or len(bank) != 5 or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                                     for p in [raw, *bank])):
        raise ValueError("Expected five aligned proposals and bounded motion")

    def gray(pic):
        return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')

    def expose(plane):
        m = np.eye(2, 3, dtype='f')
        replay = np.zeros_like(plane)
        for t in np.linspace(-.5, .5, 13):
            m[:, 2] = v*t
            replay += cv2.warpAffine(plane, m, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(replay/13., (0, 0), 1.2)

    sharp = np.stack([gray(p) for p in bank])
    replay = np.stack([expose(g) for g in sharp])
    # Estimate covariance in a 17-pixel neighbourhood, with a noise floor
    # and no correction where all hypotheses have the same response.
    x = sharp-sharp.mean(0)
    y = replay-replay.mean(0)
    xy = cv2.blur((x*y).mean(0), (17, 17))
    yy = cv2.blur((y*y).mean(0), (17, 17))
    gain = np.clip(xy/(yy+16.), 0., 1.25)
    observed = cv2.GaussianBlur(gray(raw), (0, 0), 1.2)
    correction = np.clip((observed-replay)*gain, -24., 24.)
    return np.clip(np.rint(np.asarray(bank, 'f')+correction[..., None]), 0., 255.).astype('uint8')
