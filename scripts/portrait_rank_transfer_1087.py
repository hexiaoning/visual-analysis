"""Break near ties in camera fit with a separate perturbation-robust encoder."""
import cv2
import numpy as np

from portrait_exposure_replay_1038 import choose


def evidence(raw, candidates, affine, encode):
    """Score against the sole observation under crop uncertainty and reflection."""
    def vector(pic, matrix, mirror):
        crop = cv2.warpAffine(pic, matrix, (112, 112), borderMode=cv2.BORDER_REPLICATE)
        if mirror:
            crop = cv2.flip(crop, 1)
        blob = cv2.dnn.blobFromImage(crop, 1./127.5, (112, 112), (127.5,)*3, swapRB=True)
        x = np.ravel(encode(blob))
        length = np.linalg.norm(x)
        if not np.isfinite(length) or length == 0:
            raise ValueError("invalid portrait encoding")
        return x/length

    rows = []
    for mirror in (False, True):
        bank = np.stack([vector(c, affine, mirror) for c in candidates])
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            matrix = affine.copy()
            matrix[:, 2] += [dx, dy]
            rows.append(bank@vector(raw, matrix, mirror))
    return np.quantile(rows, .2, axis=0)


def rank(screen, similarities):
    rows = screen["rows"]
    x = np.asarray(similarities, float)
    if x.shape != (len(rows),) or not np.isfinite(x).all():
        raise ValueError("one finite score per candidate required")
    ok = [r["clear"] and r["detector"] >= .32 and min(r["eye"], r["train"]) >= .55
          for r in rows]
    fit = np.array([r["eye"]+r["train"] for r in rows])
    if not any(ok):
        return []
    # Limit the adjustment to 0.02 of the two-term replay score.
    delta = np.clip(x-np.median(x[ok]), -.02, .02)
    values = [float(v) if passed else None for v, passed in zip(fit+delta, ok)]
    return choose(values, screen["links"])